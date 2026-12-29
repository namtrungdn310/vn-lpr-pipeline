"""Bounded REC/resize study with pinned native quad filtering; no GPU training or test."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
from scripts.paddle_native_rows_runtime import POLICY,digest,source_hashes


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def better(candidate,baseline):return candidate['CER']<baseline['CER'] and candidate['correct']>=baseline['correct']-1


def baseline_predictions(model_dir,current,rows):
    """Verify the complete recorded baseline against the still-frozen parent."""
    quality=current['quality_checks'];records=None
    for key,directory in [('row_refinement','row_refinement_reviews'),('confidence_guard','confidence_guard_reviews')]:
        report=quality.get(key,{})
        if report.get('fresh_full_validation_verified'):
            path=model_dir/directory/report['revision']/'fresh_validation.json'
            if path.exists():records=read(path)['rows'];break
    if records is not None:
        values=[]
        for i,row in enumerate(rows):
            stored=records[str(i)]
            if (stored['relative'],stored['reference'])!=(row['relative'],row['text']):raise ValueError('Frozen baseline validation order changed')
            values.append(stored['prediction'])
        return values
    report=quality.get('inference_review',{})
    if report.get('improves_baseline'):
        ledger=read(model_dir/'inference_reviews'/report['revision']/'full.json')['rows'];order=str(report['winner']['order'])
    else:
        found=[]
        for marker in (model_dir/'inference_reviews').glob('*/complete.json'):
            saved=read(marker)
            if saved['selected_result']['folder']==current['folder'] and saved['selected_result']['scores']==current['scores']:found.append(marker)
        if not found:raise ValueError('No complete validation record for the frozen baseline')
        ledger=read(found[-1].parent/'full.json')['rows'];order='0'
    predictions=[]
    for i,row in enumerate(rows):
        saved=ledger[str(i)]
        if (saved['relative'],saved['reference'])!=(row['relative'],row['text']):raise ValueError('Baseline validation identity changed')
        predictions.append(saved['outputs'][order]['text'])
    return predictions


def publish_selected(name,result,model_dir,work,report):
    from ocr.adaptation.search import study,promote
    from ocr.adaptation.common import directory,validate_frozen
    from ocr.config import save_json
    from ocr.paddle_suite_state import model_lock
    _,_,key,_=study();target=directory(name)
    with model_lock(ROOT/'runs/ocr_vnlp/user_selection'):
        if target.exists():
            old=validate_frozen(name);previous=old['details'].get('quality_checks',{}).get('native_quad_review',{})
            if previous.get('revision')==report['revision']:return result
            if old['details'].get('study_id')!=key:raise ValueError('Canonical study changed')
            live=old['details']['val_scores'];report['publication_baseline_scores']=live
            if not better(result['scores'],live):
                report.update(improves_baseline=False,selected_scores=live,publication_decision='Retain the newer or better live canonical selection')
                selected=read(model_dir/'component_result.json');save_json(work/'report.json',report)
                save_json(work/'complete.json',{'status':'complete','published':False,'report':report,'selected_result':selected});return selected
            archive=ROOT/'runs/ocr_vnlp/selection_history'/name/f'{digest(target/"frozen.json")[:16]}_before_native_quad_review'
            archive.parent.mkdir(parents=True,exist_ok=True)
            if archive.exists():raise FileExistsError('Native quad review archive already exists')
            save_json(work/'publication.json',{'archive':str(archive),'old_details':old['details']});target.rename(archive)
        else:
            saved=read(work/'publication.json');archive=Path(saved['archive']);old={'details':saved['old_details']}
            if not archive.exists():raise ValueError('Publication recovery archive missing')
        try:
            promote(name,result,key,old['details']['search_plan'],read(model_dir/'trials.json'));validate_frozen(name)
        except BaseException:
            if target.exists():target.rename(work/f'failed_publication_{time.time_ns()}')
            archive.rename(target);raise
        report['canonical_archive']=str(archive)
        complete=model_dir/'execution_budget_complete.json'
        if complete.exists():
            record=read(complete);record.setdefault('scores_before_native_quad_review',record['scores']);record['scores']=result['scores'];record['native_quad_report']=str(work/'report.json');save_json(complete,record)
        save_json(model_dir/'component_result.json',result)
    save_json(work/'report.json',report);save_json(work/'complete.json',{'status':'complete','published':True,'report':report,'selected_result':result})
    from scripts.watch_vnlp_model_result import snapshot,render
    output=ROOT/'runs/ocr_vnlp/audits/model_results'/name;output.mkdir(parents=True,exist_ok=True)
    state=snapshot(name);state['updated']=time.time();save_json(output/'status.json',state);(output/'result.txt').write_text(render(state),encoding='utf-8')
    return result


def review(request,*,publish=False):
    import cv2,numpy as np,psutil
    from ocr.config import save_json
    from ocr.data import image,read_split,split_signature
    from ocr.metrics import text_scores
    from ocr.paddle_suite_runtime import Preprocessor,session
    from ocr.adaptation.search import profile
    from ocr.adaptation.common import freeze,validate_frozen
    from third_party.PaddleOCR_suite.processors import CropByPolys,SortQuadBoxes
    from scripts.paddle_refined_runtime import CountNativeCrops
    from scripts.paddle_native_rows_runtime import NativeRowsPipeline,NativeQuadSorter,configure_rec_input,pipeline_from_directory
    request=Path(request);value=read(request);name=value['name'];model_dir=request.parent
    current=read(model_dir/'component_result.json');folder=Path(current['folder']);runtime=read(folder/'onnx/runtime.json');policy=read(POLICY)
    if policy['selection_split']!='val' or policy['test_used'] or policy['additional_training_trials']:raise ValueError('Invalid native quad review scope')
    if runtime['family']=='paddle_native_rows':
        report=current['quality_checks']['native_quad_review'];work=model_dir/'native_quad_reviews'/report['revision']
        if report['policy_sha256']!=digest(POLICY) or report['source_hashes']!=source_hashes():raise ValueError('Native quad policy/runtime changed after selection')
        if publish:return publish_selected(name,current,model_dir,work,report)
        return current
    with profile(current['profile']):parent_frozen=validate_frozen(name)
    candidates=[];det_candidates=[];seen=set();seen_det=set()
    for record in value['candidates']:
        donor=Path(record['folder']);rec_sha=digest(donor/'onnx/rec.onnx')
        with profile(record['profile']):validate_frozen(name)
        if rec_sha not in seen:
            seen.add(rec_sha);candidates.append({'record':record,'folder':str(donor),'rec_sha256':rec_sha,'name':donor.parents[1].name})
        det_sha=digest(donor/'onnx/det.onnx')
        if det_sha not in seen_det:
            seen_det.add(det_sha);det_candidates.append({'record':record,'folder':str(donor),'det_sha256':det_sha,'name':donor.parents[1].name})
    identity={'policy_sha256':digest(POLICY),'source_hashes':source_hashes(),'review_code_sha256':digest(__file__),
        'parent_frozen_sha256':digest(folder/'frozen.json'),'rec_candidates':[{k:c[k] for k in ['folder','rec_sha256','name']} for c in candidates],
        'det_candidates':[{k:c[k] for k in ['folder','det_sha256','name']} for c in det_candidates]}
    revision=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    work=model_dir/'native_quad_reviews'/revision;work.mkdir(parents=True,exist_ok=True);marker=work/'complete.json'
    if marker.exists():
        saved=read(marker)
        if publish and saved['report']['improves_baseline']:return publish_selected(name,saved['selected_result'],model_dir,work,saved['report'])
        return saved['selected_result']
    psutil.Process().cpu_affinity([4,6,8,10]);cv2.setNumThreads(1)
    dataset=ROOT/value['base_config']['dataset'];rows=read_split(dataset,'val','det');references=[r['text'] for r in rows]
    rule={k:policy[k] for k in ['minimum_native_line_characters','native_complete_min_characters','minimum_row_confidence','native_quad_min_size']}
    train_min=(min(len(r['text']) for r in read_split(dataset,'train','rec')),min(len(r['text']) for r in read_split(dataset,'train','det')))
    if train_min!=(rule['minimum_native_line_characters'],rule['native_complete_min_characters']):raise ValueError('Length rules differ from training labels')
    if text_scores(baseline_predictions(model_dir,current,rows),references)!=current['scores']:raise ValueError('Frozen baseline validation does not reproduce')
    indices=random.Random(policy['pilot_seed']).sample(range(len(rows)),min(policy['pilot_samples'],len(rows)))
    plan={'identity':identity,'policy':policy,'baseline_scores':current['scores'],'parent_folder':str(folder),'val_signature':split_signature(rows),'pilot_indices':indices}
    if (work/'plan.json').exists() and read(work/'plan.json')!=plan:raise ValueError('Native review identity changed')
    save_json(work/'plan.json',plan)
    for task in ['det','rec']:
        target=folder/'source'/task/'inference.yml';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(folder/'onnx'/f'{task}.yml',target)
    native=NativeRowsPipeline(folder,runtime['resize'],4,postprocess=runtime.get('postprocess'),drop_score=runtime.get('drop_score',0),layout_rescue=True,rule={**rule,'rec_input_mode':'dynamic'})
    engines={};detectors={};variants=[]
    for det_candidate in det_candidates:
        det_folder=Path(det_candidate['folder']);det_runtime=read(det_folder/'onnx/runtime.json')
        det_engine=session(det_folder/'onnx/det.onnx',4);det_pre=Preprocessor(det_folder,det_runtime['resize'])
        cache_key=det_candidate['det_sha256'][:16]+'_'+hashlib.sha256(json.dumps(det_runtime['resize'],sort_keys=True).encode()).hexdigest()[:10]
        cache=model_dir/'inference_cache'/cache_key;cache.mkdir(parents=True,exist_ok=True)
        detectors[det_candidate['det_sha256']]={'engine':det_engine,'pre':det_pre,'cache':cache,'resize':det_runtime['resize']}
        for candidate in candidates:
            donor=Path(candidate['folder'])
            if candidate['rec_sha256'] not in engines:engines[candidate['rec_sha256']]=session(donor/'onnx/rec.onnx',4)
            for mode in policy['rec_input_modes']:
                pipeline=object.__new__(NativeRowsPipeline);pipeline.rule={**rule,'rec_input_mode':mode};pipeline.pre=Preprocessor(donor,det_runtime['resize'])
                if pipeline.pre.decoder.character!=native.pre.decoder.character:raise ValueError('REC dictionary differs across candidates')
                configure_rec_input(pipeline.pre,mode);pipeline.det=det_engine;pipeline.rec=engines[candidate['rec_sha256']]
                pipeline.postprocess=runtime.get('postprocess');pipeline.drop_score=runtime.get('drop_score',0);pipeline.layout_rescue=True
                pipeline.sort=NativeQuadSorter(SortQuadBoxes(),pipeline);pipeline.cropper=CountNativeCrops(CropByPolys(),pipeline);pipeline.records=[];pipeline.native_crop_count=0
                variants.append({'pipeline':pipeline,'det_candidate':det_candidate,'candidate':candidate,'mode':mode,'order':len(variants)})
    pilotfile=work/'pilot_predictions.json';pilot=read(pilotfile) if pilotfile.exists() else {'rows':{}}
    for n,index in enumerate(indices):
        if str(index) in pilot['rows']:continue
        pixels=image(rows[index]['path']);raws={}
        for det_sha,detector in detectors.items():
            cached=detector['cache']/f'{index:05d}.npz'
            if cached.exists():
                with np.load(cached) as data:raws[det_sha]=([data['prob']],data['shapes'])
            else:
                inputs,shapes=detector['pre'].det_input(pixels);outputs=detector['engine'].run(None,{detector['engine'].get_inputs()[0].name:inputs})
                if not np.isfinite(outputs[0]).all():raise ValueError('Nonfinite DET pilot output')
                temporary=cached.with_suffix('.pending.npz');np.savez_compressed(temporary,prob=outputs[0],shapes=shapes);temporary.replace(cached);raws[det_sha]=(outputs,shapes)
        pilot['rows'][str(index)]={str(v['order']):v['pipeline'].recognize(pixels,raws[v['det_candidate']['det_sha256']])['text'] for v in variants}
        if n%8==0 or n+1==len(indices):
            save_json(pilotfile,pilot);save_json(work/'progress.json',{'stage':'pilot','completed':len(pilot['rows']),'total':len(indices),'updated':time.time()})
            print('NATIVE_QUAD_PILOT',name,len(pilot['rows']),len(indices),flush=True)
    summary=[{'order':v['order'],'det_candidate':v['det_candidate']['name'],'det_sha256':v['det_candidate']['det_sha256'],'det_folder':v['det_candidate']['folder'],
        'rec_candidate':v['candidate']['name'],'rec_sha256':v['candidate']['rec_sha256'],'rec_folder':v['candidate']['folder'],'rec_input_mode':v['mode'],
        'scores':text_scores([pilot['rows'][str(i)][str(v['order'])] for i in indices],[references[i] for i in indices])} for v in variants]
    maximum=max(s['scores']['correct'] for s in summary);winner=min([s for s in summary if s['scores']['correct']>=maximum-1],key=lambda s:(s['scores']['CER'],-s['scores']['ACC'],s['order']))
    save_json(work/'pilot_summary.json',summary);chosen=variants[winner['order']];donor=Path(chosen['candidate']['folder']);det_donor=Path(chosen['det_candidate']['folder'])
    run=work/'selected';target=run/name;(target/'onnx').mkdir(parents=True,exist_ok=True)
    cfg=copy.deepcopy(value['base_config']);cfg['run_dir']=run.relative_to(ROOT).as_posix();cfg['prepared_data_dir']='runs/ocr_vnlp/data'
    cfg['trial_context']={'model':name,'trial':'native_quad_review','attempt':0,'smoke':False,'spec':{'revision':revision,'selection_split':'val','additional_training_trials':0}}
    config=run/'profile.json';save_json(config,cfg)
    for file in (folder/'onnx').iterdir():
        if file.is_file():shutil.copy2(file,target/'onnx'/file.name)
    for file in ['rec.onnx','rec.yml']:shutil.copy2(donor/'onnx'/file,target/'onnx'/file)
    for file in ['det.onnx','det.yml']:shutil.copy2(det_donor/'onnx'/file,target/'onnx'/file)
    for file in (target/'onnx').glob('export_compat*.json'):
        replacement=det_donor/'onnx'/file.name
        if replacement.exists():shutil.copy2(replacement,file)
        else:file.unlink()
    for file in (det_donor/'onnx').glob('export_compat*.json'):shutil.copy2(file,target/'onnx'/file.name)
    runtime=copy.deepcopy(runtime);runtime['resize']=detectors[chosen['det_candidate']['det_sha256']]['resize'];runtime['family']='paddle_native_rows';runtime['native_quad_review']={'rule':chosen['pipeline'].rule,'source_hashes':source_hashes(),'policy_sha256':digest(POLICY)}
    save_json(target/'onnx/runtime.json',runtime);pipeline=pipeline_from_directory(target,4)
    freshfile=work/'fresh_validation.json';fresh=read(freshfile) if freshfile.exists() else {'rows':{},'val_signature':split_signature(rows)}
    if fresh['val_signature']!=split_signature(rows):raise ValueError('Fresh validation identity changed')
    for i,row in enumerate(rows):
        if str(i) in fresh['rows']:continue
        output=pipeline(image(row['path']));fresh['rows'][str(i)]={'prediction':output['text'],'reference':row['text'],'relative':row['relative'],'source':output['source']}
        if i%10==0 or i+1==len(rows):
            save_json(freshfile,fresh);save_json(work/'progress.json',{'stage':'fresh_full_validation','completed':len(fresh['rows']),'total':len(rows),'updated':time.time()})
            print('NATIVE_QUAD_VALIDATION',name,len(fresh['rows']),len(rows),flush=True)
    scores=text_scores([fresh['rows'][str(i)]['prediction'] for i in range(len(rows))],references);improves=better(scores,current['scores'])
    quality=current['quality_checks'];guard_parent=quality.get('confidence_guard',{}).get('selected_scores') or quality.get('row_refinement',{}).get('baseline_scores') or current['scores']
    report={**identity,'revision':revision,'status':'passed','selection_split':'val','test_used':False,'additional_training_trials':0,'baseline_scores':current['scores'],'guard_parent_scores':guard_parent,
        'candidate_scores':scores,'selected_scores':scores if improves else current['scores'],'improves_baseline':improves,'pilot_winner':winner,'pilot_candidates':len(summary),'pilot_samples':len(indices),
        'fresh_full_validation_verified':True,'val_signature':split_signature(rows),'baseline_validation_record_verified':True,'validation_affinity':[4,6,8,10],'validation_ort_threads':4,'timing_benchmark_performed':False,'native_filter_source':{
            'path':'third_party/PaddleOCR_training/tools/infer/predict_det.py','sha256':digest(ROOT/'third_party/PaddleOCR_training/tools/infer/predict_det.py'),'source_revision':value['base_config']['sources']['paddle']['revision']},
        'rule':chosen['pipeline'].rule,'policy':policy,'selected_rec_source':chosen['candidate']['folder'],'selected_det_source':chosen['det_candidate']['folder']}
    if not improves:
        save_json(work/'report.json',report);save_json(marker,{'status':'complete','published':False,'report':report,'selected_result':current});return current
    details=copy.deepcopy(parent_frozen['details']);updated_quality=copy.deepcopy(quality);updated_quality['native_quad_review']=report;details['quality_checks']=updated_quality
    updated_quality['selection_before_native_quad']={k:copy.deepcopy(quality.get(k)) for k in ['selected','epoch0_components_selected']}
    donor_record=chosen['candidate']['record'];rec_index=next(i for i,c in enumerate(value['candidates']) if c['folder']==str(donor))
    if isinstance(updated_quality.get('selected'),dict):updated_quality['selected'].update(rec_index=rec_index,scores=scores,rec_input_mode=chosen['mode'])
    if isinstance(updated_quality.get('epoch0_components_selected'),dict):updated_quality['epoch0_components_selected']['rec']=bool(donor_record.get('baseline_only'))
    det_record=chosen['det_candidate']['record'];det_index=next(i for i,c in enumerate(value['candidates']) if c['folder']==str(det_donor))
    if isinstance(updated_quality.get('selected'),dict):updated_quality['selected']['det_index']=det_index
    if isinstance(updated_quality.get('epoch0_components_selected'),dict):updated_quality['epoch0_components_selected']['det']=bool(det_record.get('baseline_only'))
    donor_frozen=read(donor/'frozen.json');details['component_training_configs']['rec']=donor_frozen['training_config'];details['conversion_checks']['rec']=donor_frozen['details']['conversion_checks']
    details['selected_rec_source']={'folder':str(donor),'onnx_sha256':chosen['candidate']['rec_sha256'],'conversion_provenance':donor_frozen['details']}
    det_frozen=read(det_donor/'frozen.json');details['component_training_configs']['det']=det_frozen['training_config'];details['conversion_checks']['det']=det_frozen['details']['conversion_checks']
    details['selected_det_source']={'folder':str(det_donor),'onnx_sha256':chosen['det_candidate']['det_sha256'],'conversion_provenance':det_frozen['details']}
    save_json(target/'onnx/native_quad_review.json',report)
    with profile(config):freeze(name,details);validate_frozen(name)
    result=copy.deepcopy(current);result.update(folder=str(target),profile=str(config),scores=scores,quality_checks=updated_quality)
    if donor_record.get('baseline_only'):result.setdefault('component_convergence',{})['rec']='pretrained_epoch0_selected'
    else:
        from ocr.adaptation.search import convergence
        result.setdefault('component_convergence',{})['rec']=convergence(donor_record.get('curves',{}),donor_record['spec']['epochs'],read(ROOT/'configs/ocr/vnlp_automation.json')['late_best_fraction']).get('rec','not_checked')
    if det_record.get('baseline_only'):result.setdefault('component_convergence',{})['det']='pretrained_epoch0_selected'
    else:
        from ocr.adaptation.search import convergence
        result.setdefault('component_convergence',{})['det']=convergence(det_record.get('curves',{}),det_record['spec']['epochs'],read(ROOT/'configs/ocr/vnlp_automation.json')['late_best_fraction']).get('det','not_checked')
    result['component_source_folders']=sorted(set([*current.get('component_source_folders',[]),str(donor),str(det_donor)]))
    save_json(work/'selected_result.json',result);save_json(work/'report.json',report);save_json(marker,{'status':'complete','published':False,'report':report,'selected_result':result})
    if publish:return publish_selected(name,result,model_dir,work,report)
    backup=model_dir/'component_result_before_native_quad_review.json'
    if not backup.exists():shutil.copy2(model_dir/'component_result.json',backup)
    save_json(model_dir/'component_result.json',result);print('NATIVE_QUAD_COMPLETE',name,json.dumps(scores),flush=True);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--request',required=True);parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    review(args.request,publish=args.publish)
