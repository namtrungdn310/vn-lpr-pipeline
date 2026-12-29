"""Confirm a common image-row confidence safeguard on full validation, never test."""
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
from scripts.paddle_guarded_runtime import POLICY,digest,guard_result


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
            previous=old['details'].get('quality_checks',{}).get('confidence_guard',{})
            if previous.get('revision')==report['revision']:
                save_json(work/'complete.json',{'status':'complete','published':True,'report':report,'selected_result':result})
                return
            if old['details'].get('study_id')!=key:raise ValueError('Canonical study changed')
            archive=ROOT/'runs/ocr_vnlp/selection_history'/name/f'{digest(target/"frozen.json")[:16]}_before_confidence_guard'
            if archive.exists():raise FileExistsError('Existing confidence-guard publication archive')
            archive.parent.mkdir(parents=True,exist_ok=True)
            save_json(work/'publication.json',{'archive':str(archive),'old_details':old['details']})
            target.rename(archive)
        else:
            record=read(work/'publication.json');archive=Path(record['archive']);old={'details':record['old_details']}
            if not archive.exists():raise ValueError('Publication archive missing')
        try:
            promote(name,result,key,old['details']['search_plan'],read(model_dir/'trials.json'));validate_frozen(name)
        except BaseException:
            if target.exists():target.rename(work/f'failed_publication_{time.time_ns()}')
            archive.rename(target);raise
        report['canonical_archive']=str(archive)
    save_json(work/'report.json',report)
    save_json(work/'complete.json',{'status':'complete','published':True,'report':report,'selected_result':result})


def review(request,*,publish=False):
    import cv2
    import psutil
    from ocr.config import save_json
    from ocr.data import read_split,image,split_signature
    from ocr.metrics import text_scores
    from ocr.adaptation.search import profile
    from ocr.adaptation.common import freeze,validate_frozen
    from scripts.paddle_guarded_runtime import pipeline_from_directory
    policy=read(POLICY)
    if policy['selection_split']!='val' or policy['test_used'] or policy['additional_training_trials']:
        raise ValueError('Confidence safeguard must use validation only and cannot train')
    request=Path(request);value=read(request);name=value['name'];model_dir=request.parent
    current=read(model_dir/'component_result.json');folder=Path(current['folder']);runtime=read(folder/'onnx/runtime.json')
    if runtime['family']=='paddle_guarded':
        report=current['quality_checks']['confidence_guard'];work=model_dir/'confidence_guard_reviews'/report['revision']
        if report['policy_sha256']!=digest(POLICY):raise ValueError('Guard policy changed after selection')
        if publish:publish_selected(name,current,model_dir,work,report)
        return current
    base=current.get('quality_checks',{}).get('inference_review',{})
    identity={'policy_sha256':digest(POLICY),'guard_runtime_sha256':digest(ROOT/'scripts/paddle_guarded_runtime.py'),
        'review_code_sha256':digest(__file__),'base_revision':base.get('revision'),
        'source_frozen_sha256':digest(folder/'frozen.json')}
    revision=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    work=model_dir/'confidence_guard_reviews'/revision;work.mkdir(parents=True,exist_ok=True);marker=work/'complete.json'
    if marker.exists():
        saved=read(marker)
        if publish and saved['report']['improves_baseline']:publish_selected(name,saved['selected_result'],model_dir,work,saved['report'])
        return saved['selected_result']
    save_json(work/'plan.json',{'identity':identity,'policy':policy,'base_scores':current['scores'],'selection_split':'val','test_used':False})
    report={**identity,'revision':revision,'status':'passed','selection_split':'val','test_used':False,
        'additional_training_trials':0,'policy':policy,'baseline_scores':current['scores'],'improves_baseline':False}
    if runtime['family']!='paddle_reviewed':
        report.update(decision='No selected image-row rescue to guard',selected_scores=current['scores'])
        save_json(work/'report.json',report);save_json(marker,{'status':'complete','published':False,'report':report,'selected_result':current});return current
    base_work=model_dir/'inference_reviews'/base['revision'];trace=read(base_work/'full.json')['rows']
    order=str(base['winner']['order']);ordered=[trace[str(i)] for i in range(len(trace))]
    references=[row['reference'] for row in ordered];native_outputs=[row['outputs'][order] for row in ordered]
    if text_scores([o['text'] for o in native_outputs],references)!=current['scores']:raise ValueError('Parent inference trace disagrees')
    expected=[guard_result(o,policy['minimum_row_confidence'])['text'] for o in native_outputs]
    candidate=text_scores(expected,references)
    improves=candidate['CER']<current['scores']['CER'] and candidate['correct']>=current['scores']['correct']-1
    report.update(candidate_scores=candidate,improves_baseline=improves,selected_scores=candidate if improves else current['scores'])
    if not improves:
        save_json(work/'report.json',report);save_json(marker,{'status':'complete','published':False,'report':report,'selected_result':current});return current
    run=work/'selected';target=run/name;(target/'onnx').mkdir(parents=True,exist_ok=True)
    cfg=copy.deepcopy(value['base_config']);cfg['run_dir']=run.relative_to(ROOT).as_posix();cfg['prepared_data_dir']='runs/ocr_vnlp/data'
    cfg['trial_context']={'model':name,'trial':'confidence_guard','attempt':0,'smoke':False,'spec':{'revision':revision,'selection_split':'val','additional_training_trials':0}}
    config=run/'profile.json';save_json(config,cfg)
    for file in (folder/'onnx').iterdir():
        if file.is_file():shutil.copy2(file,target/'onnx'/file.name)
    runtime=copy.deepcopy(runtime);runtime['family']='paddle_guarded'
    runtime['confidence_guard']={'minimum_row_confidence':policy['minimum_row_confidence'],'policy_sha256':digest(POLICY),
        'source_sha256':identity['guard_runtime_sha256']}
    save_json(target/'onnx/runtime.json',runtime)
    psutil.Process().cpu_affinity([0,2,4,6]);cv2.setNumThreads(1)
    rows=read_split(ROOT/value['base_config']['dataset'],'val','det')
    if len(rows)!=len(ordered):raise ValueError('Validation size changed')
    for row,saved in zip(rows,ordered):
        if (row['relative'],row['text'])!=(saved['relative'],saved['reference']):raise ValueError('Validation order/labels changed')
    validation_signature=split_signature(rows);save_json(work/'validation_identity.json',{'signature':validation_signature})
    ledger_path=work/'fresh_validation.json';ledger=read(ledger_path) if ledger_path.exists() else {'rows':{},'val_signature':validation_signature}
    if ledger['val_signature']!=validation_signature:raise ValueError('Validation identity changed')
    pipeline=pipeline_from_directory(target,4)
    for index,row in enumerate(rows):
        key=str(index)
        if key in ledger['rows']:continue
        actual=pipeline(image(row['path']))['text']
        if actual!=expected[index]:raise ValueError(f'Fresh production inference differs at validation index {index}')
        ledger['rows'][key]={'prediction':actual,'reference':row['text'],'relative':row['relative']}
        if index%10==0 or index+1==len(rows):
            save_json(ledger_path,ledger);save_json(work/'progress.json',{'completed':len(ledger['rows']),'total':len(rows),'stage':'fresh_full_validation','updated':time.time()})
            print('CONFIDENCE_GUARD_VALIDATION',name,len(ledger['rows']),len(rows),flush=True)
    actual_scores=text_scores([ledger['rows'][str(i)]['prediction'] for i in range(len(rows))],references)
    if actual_scores!=candidate:raise ValueError('Fresh validation did not reproduce replay score')
    report.update(fresh_full_validation_verified=True,val_signature=validation_signature)
    old=read(folder/'frozen.json');details=copy.deepcopy(old['details']);quality=copy.deepcopy(current['quality_checks'])
    quality['confidence_guard']=report;details['quality_checks']=quality;details['confidence_guard']=report
    save_json(target/'onnx/confidence_guard_review.json',report)
    with profile(config):freeze(name,details);validate_frozen(name)
    result=copy.deepcopy(current);result.update(folder=str(target),profile=str(config),scores=candidate,quality_checks=quality)
    archive=model_dir/'component_result_before_confidence_guard.json'
    if not archive.exists():shutil.copy2(model_dir/'component_result.json',archive)
    save_json(work/'selected_result.json',result);save_json(model_dir/'component_result.json',result)
    save_json(work/'report.json',report);save_json(marker,{'status':'complete','published':False,'report':report,'selected_result':result})
    if publish:publish_selected(name,result,model_dir,work,report)
    print('CONFIDENCE_GUARD_COMPLETE',name,json.dumps(report),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--request',required=True);parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    review(args.request,publish=args.publish)
