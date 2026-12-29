"""Review a fixed train-derived Paddle row recipe, with fresh full-val confirmation."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
from scripts.paddle_refined_runtime import POLICY,digest,refine_result


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def publish_selected(name,result,model_dir,work,report):
    from ocr.adaptation.search import study,promote
    from ocr.adaptation.common import directory,validate_frozen
    from ocr.config import save_json
    from ocr.paddle_suite_state import model_lock
    _,_,key,_=study();target=directory(name)
    with model_lock(ROOT/'runs/ocr_vnlp/user_selection'):
        if target.exists():
            old=validate_frozen(name)
            if old['details'].get('quality_checks',{}).get('row_refinement',{}).get('revision')==report['revision']:return
            if old['details'].get('study_id')!=key:raise ValueError('Canonical study changed')
            archive=ROOT/'runs/ocr_vnlp/selection_history'/name/f'{digest(target/"frozen.json")[:16]}_before_row_refinement'
            archive.parent.mkdir(parents=True,exist_ok=True)
            if archive.exists():raise FileExistsError('Row review publication archive exists')
            save_json(work/'publication.json',{'archive':str(archive),'old_details':old['details']});target.rename(archive)
        else:
            interrupted=read(work/'publication.json');archive=Path(interrupted['archive']);old={'details':interrupted['old_details']}
            if not archive.exists():raise ValueError('Publication recovery archive missing')
        try:
            promote(name,result,key,old['details']['search_plan'],read(model_dir/'trials.json'));validate_frozen(name)
        except BaseException:
            if target.exists():target.rename(work/f'failed_publication_{time.time_ns()}')
            archive.rename(target);raise
        report['canonical_archive']=str(archive)
        completed=model_dir/'execution_budget_complete.json'
        if completed.exists():
            value=read(completed);value.setdefault('scores_before_row_refinement',value['scores']);value['scores']=result['scores'];value['row_refinement_report']=str(work/'report.json');save_json(completed,value)
    save_json(work/'report.json',report)
    save_json(work/'complete.json',{'status':'complete','published':True,'report':report,'selected_result':result})
    from scripts.watch_vnlp_model_result import snapshot,render
    output=ROOT/'runs/ocr_vnlp/audits/model_results'/name;output.mkdir(parents=True,exist_ok=True)
    latest=snapshot(name);latest['updated']=time.time();save_json(output/'status.json',latest);(output/'result.txt').write_text(render(latest),encoding='utf-8')


def review(request,*,publish=False):
    import cv2,numpy as np,psutil
    from ocr.config import save_json
    from ocr.data import read_split,image,split_signature
    from ocr.metrics import text_scores
    from ocr.adaptation.search import profile
    from ocr.adaptation.common import freeze,validate_frozen
    from scripts.paddle_guarded_runtime import guard_result
    from scripts.paddle_refined_runtime import RefinedPipeline,pipeline_from_directory
    request=Path(request);value=read(request);name=value['name'];model_dir=request.parent
    current=read(model_dir/'component_result.json');folder=Path(current['folder']);runtime=read(folder/'onnx/runtime.json');policy=read(POLICY)
    if policy['selection_split']!='val' or policy['test_used'] or policy['additional_training_trials']:raise ValueError('Invalid validation-only refinement scope')
    if runtime['family']=='paddle_refined':
        report=current['quality_checks']['row_refinement'];work=model_dir/'row_refinement_reviews'/report['revision']
        if report['policy_sha256']!=digest(POLICY):raise ValueError('Row policy changed after selection')
        if publish:publish_selected(name,current,model_dir,work,report)
        return current
    with profile(current['profile']):validate_frozen(name)
    identity={'policy_sha256':digest(POLICY),'runtime_sha256':digest(ROOT/'scripts/paddle_refined_runtime.py'),
        'review_code_sha256':digest(__file__),'parent_frozen_sha256':digest(folder/'frozen.json')}
    revision=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    work=model_dir/'row_refinement_reviews'/revision;work.mkdir(parents=True,exist_ok=True);marker=work/'complete.json'
    if marker.exists():
        saved=read(marker)
        if publish and saved['report']['improves_baseline']:publish_selected(name,saved['selected_result'],model_dir,work,saved['report'])
        return saved['selected_result']
    psutil.Process().cpu_affinity([0,2,4,6]);cv2.setNumThreads(1)
    dataset=ROOT/value['base_config']['dataset'];rows=read_split(dataset,'val','det');references=[r['text'] for r in rows]
    rule={k:policy[k] for k in ['minimum_native_line_characters','native_complete_min_characters','minimum_row_confidence']}
    train_min_line=min(len(r['text']) for r in read_split(dataset,'train','rec'));train_min_plate=min(len(r['text']) for r in read_split(dataset,'train','det'))
    if (rule['minimum_native_line_characters'],rule['native_complete_min_characters'])!=(train_min_line,train_min_plate):raise ValueError('Row thresholds disagree with the training split')
    plan={'identity':identity,'policy':policy,'baseline_scores':current['scores'],'source_folder':str(folder),'val_signature':split_signature(rows)}
    if (work/'plan.json').exists() and read(work/'plan.json')!=plan:raise ValueError('Row review identity changed')
    save_json(work/'plan.json',plan)
    for task in ['det','rec']:
        target=folder/'source'/task/'inference.yml';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(folder/'onnx'/f'{task}.yml',target)
    traces=None;base=current.get('quality_checks',{}).get('inference_review',{})
    if base.get('improves_baseline'):
        old=model_dir/'inference_reviews'/base['revision']/'full.json'
        if old.exists():
            ledger=read(old)['rows'];candidate=str(base['winner']['order'])
            if len(ledger)==len(rows) and all(ledger[str(i)]['outputs']['0']['text']==ledger[str(i)]['outputs'][candidate]['native_text'] for i in range(len(rows))):
                traces=[{'reviewed':ledger[str(i)]['outputs'][candidate],'native':ledger[str(i)]['outputs']['0']} for i in range(len(rows))]
                for row,saved in zip(rows,[ledger[str(i)] for i in range(len(rows))]):
                    if (row['relative'],row['text'])!=(saved['relative'],saved['reference']):raise ValueError('Validation trace order changed')
    if traces is None:
        probe=RefinedPipeline(folder,runtime['resize'],4,postprocess=runtime.get('postprocess'),drop_score=runtime.get('drop_score',0),
            layout_rescue=runtime.get('inference_review',{}).get('layout_rescue',False),rule=rule)
        tracefile=work/'source_trace.json';saved=read(tracefile) if tracefile.exists() else {'rows':{}}
        cache_key=digest(folder/'onnx/det.onnx')[:16]+'_'+hashlib.sha256(json.dumps(runtime['resize'],sort_keys=True).encode()).hexdigest()[:10]
        cache=model_dir/'inference_cache'/cache_key
        for i,row in enumerate(rows):
            if str(i) in saved['rows']:continue
            pixels=image(row['path']);cached=cache/f'{i:05d}.npz'
            if cached.exists():
                with np.load(cached) as raw:outputs=([raw['prob']],raw['shapes'])
            else:outputs=probe.detect_raw(pixels)
            probe.recognize(pixels,outputs)
            saved['rows'][str(i)]={'reviewed':probe.original_output,'native':{'text':probe.original_output['native_text'],'lines':probe.native_lines,'confidence':probe.native_confidence}}
            if i%10==0 or i+1==len(rows):save_json(tracefile,saved);save_json(work/'progress.json',{'stage':'source_trace','completed':len(saved['rows']),'total':len(rows),'updated':time.time()})
        traces=[saved['rows'][str(i)] for i in range(len(rows))]
    original=[];expected=[]
    for t in traces:
        raw=t['reviewed'];baseline=guard_result(raw,runtime['confidence_guard']['minimum_row_confidence']) if runtime['family']=='paddle_guarded' else raw
        original.append(baseline['text']);expected.append(refine_result(raw,t['native']['lines'],t['native']['confidence'],rule)['text'])
    if text_scores(original,references)!=current['scores']:raise ValueError('Row review failed to reproduce the complete parent pipeline')
    candidate=text_scores(expected,references);improves=candidate['CER']<current['scores']['CER'] and candidate['correct']>=current['scores']['correct']-1
    report={**identity,'revision':revision,'status':'passed','selection_split':'val','test_used':False,'additional_training_trials':0,
        'baseline_scores':current['scores'],'candidate_scores':candidate,'selected_scores':candidate if improves else current['scores'],
        'improves_baseline':improves,'rule':rule,'policy':policy,'training_line_min':train_min_line,'training_plate_min':train_min_plate,
        'parent_pipeline_reproduced':True,'source_folder':str(folder),'source_scope':'Pixels only at inference; train labels define length limits; validation chooses between baseline and the fixed recipe.'}
    if not improves:
        save_json(work/'report.json',report);save_json(marker,{'status':'complete','published':False,'report':report,'selected_result':current});return current
    run=work/'selected';target=run/name;(target/'onnx').mkdir(parents=True,exist_ok=True)
    cfg=copy.deepcopy(value['base_config']);cfg['run_dir']=run.relative_to(ROOT).as_posix();cfg['prepared_data_dir']='runs/ocr_vnlp/data'
    cfg['trial_context']={'model':name,'trial':'row_refinement','attempt':0,'smoke':False,'spec':{'revision':revision,'additional_training_trials':0,'selection_split':'val'}}
    config=run/'profile.json';save_json(config,cfg)
    for file in (folder/'onnx').iterdir():
        if file.is_file():shutil.copy2(file,target/'onnx'/file.name)
    runtime=copy.deepcopy(runtime);runtime['family']='paddle_refined';runtime['row_refinement']={'rule':rule,'policy_sha256':digest(POLICY),'source_sha256':identity['runtime_sha256']}
    save_json(target/'onnx/runtime.json',runtime);pipeline=pipeline_from_directory(target,4)
    freshfile=work/'fresh_validation.json';fresh=read(freshfile) if freshfile.exists() else {'rows':{},'val_signature':split_signature(rows)}
    if fresh['val_signature']!=split_signature(rows):raise ValueError('Validation changed during fresh review')
    for i,row in enumerate(rows):
        if str(i) in fresh['rows']:continue
        text=pipeline(image(row['path']))['text']
        if text!=expected[i]:raise ValueError(f'Fresh row-refined production inference differs at {i}')
        fresh['rows'][str(i)]={'prediction':text,'reference':row['text'],'relative':row['relative']}
        if i%10==0 or i+1==len(rows):
            save_json(freshfile,fresh);save_json(work/'progress.json',{'stage':'fresh_full_validation','completed':len(fresh['rows']),'total':len(rows),'updated':time.time()})
            print('ROW_REFINEMENT_VALIDATION',name,len(fresh['rows']),len(rows),flush=True)
    if text_scores([fresh['rows'][str(i)]['prediction'] for i in range(len(rows))],references)!=candidate:raise ValueError('Fresh refined scores disagree')
    report.update(fresh_full_validation_verified=True,val_signature=split_signature(rows))
    old=read(folder/'frozen.json');details=copy.deepcopy(old['details']);quality=copy.deepcopy(current['quality_checks']);quality['row_refinement']=report;details['quality_checks']=quality
    save_json(target/'onnx/row_refinement_review.json',report)
    with profile(config):freeze(name,details);validate_frozen(name)
    selected=copy.deepcopy(current);selected.update(folder=str(target),profile=str(config),scores=candidate,quality_checks=quality)
    backup=model_dir/'component_result_before_row_refinement.json'
    if not backup.exists():shutil.copy2(model_dir/'component_result.json',backup)
    save_json(work/'selected_result.json',selected);save_json(model_dir/'component_result.json',selected);save_json(work/'report.json',report)
    save_json(marker,{'status':'complete','published':False,'report':report,'selected_result':selected})
    if publish:publish_selected(name,selected,model_dir,work,report)
    print('ROW_REFINEMENT_COMPLETE',name,json.dumps(report),flush=True);return selected


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--request',required=True);parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    review(args.request,publish=args.publish)
