"""Bounded validation-only inference review after native Paddle component selection."""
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
POLICY=ROOT/'configs/ocr/paddle_inference_review.json'
PROCESSORS=ROOT/'third_party/PaddleOCR_suite/processors.py'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose(scores,samples):
    maximum=max(r['scores']['correct'] for r in scores)
    eligible=[r for r in scores if r['scores']['correct']>=maximum-1]
    return min(eligible,key=lambda r:(r['scores']['CER'],-r['scores']['ACC'],r['order']))


def publish_selected(name,selected_result,model_dir,work,report):
    from ocr.config import save_json
    from ocr.paddle_suite_state import model_lock
    from ocr.adaptation.search import promote,study
    from ocr.adaptation.common import directory,validate_frozen
    _,_,key,_=study();target=directory(name)
    with model_lock(ROOT/'runs/ocr_vnlp/user_selection'):
        if target.exists():
            old=validate_frozen(name)
            current=old['details'].get('quality_checks',{}).get('inference_review',{})
            if current.get('revision')==report['revision']:return
            if old['details'].get('study_id')!=key:raise ValueError('Canonical model study changed')
            archive=ROOT/'runs/ocr_vnlp/selection_history'/name/f'{digest(target/"frozen.json")[:16]}_before_inference_review'
            archive.parent.mkdir(parents=True,exist_ok=True)
            if archive.exists():raise FileExistsError('Existing canonical archive; inspect publication')
            save_json(work/'publication.json',{'archive':str(archive),'old_details':old['details']})
            target.rename(archive)
        else:
            interrupted=read(work/'publication.json');archive=Path(interrupted['archive'])
            old={'details':interrupted['old_details']}
            if not archive.exists():raise ValueError('Missing publication recovery archive')
        try:
            promote(name,selected_result,key,old['details']['search_plan'],read(model_dir/'trials.json'))
            validate_frozen(name)
        except BaseException:
            if target.exists():target.rename(work/f'failed_publication_{time.time_ns()}')
            archive.rename(target);raise
        report['canonical_archive']=str(archive)
    save_json(work/'report.json',report)
    save_json(work/'complete.json',{'status':'complete','published':True,'selected_result':selected_result,'report':report})


def review(request,*,publish=False):
    import cv2
    import numpy as np
    import psutil
    from ocr.config import save_json
    from ocr.data import image,read_split
    from ocr.metrics import text_scores
    from ocr.paddle_suite_runtime import PaddlePipeline,session
    from ocr.adaptation.search import profile
    from ocr.adaptation.common import freeze,validate_frozen
    from scripts.reviewed_paddle_runtime import ReviewedPaddlePipeline,source_hashes
    policy=read(POLICY)
    if policy['selection_split']!='val' or policy['test_used_for_selection'] or policy['additional_training_trials']!=0:
        raise ValueError('Inference review must not train or use test')
    value=read(request);name=value['name'];model_dir=Path(request).parent
    original_result=read(model_dir/'component_result.json');original_folder=Path(original_result['folder'])
    runtime=read(original_folder/'onnx/runtime.json')
    if runtime['family']=='paddle_reviewed':
        if original_result.get('quality_checks',{}).get('inference_review',{}).get('policy_sha256')!=digest(POLICY):
            raise ValueError('Review policy changed after model selection')
        report=original_result['inference_review'];work=model_dir/'inference_reviews'/report['revision']
        if publish:publish_selected(name,original_result,model_dir,work,report)
        return original_result
    revision=hashlib.sha256((digest(POLICY)+digest(Path(__file__))+json.dumps(source_hashes(),sort_keys=True)+digest(PROCESSORS)).encode()).hexdigest()[:16]
    work=model_dir/'inference_reviews'/revision;work.mkdir(parents=True,exist_ok=True)
    marker=work/'complete.json'
    if marker.exists():
        saved=read(marker)
        if publish and saved['report']['improves_baseline']:
            publish_selected(name,saved['selected_result'],model_dir,work,saved['report'])
        return saved['selected_result']
    psutil.Process().cpu_affinity([0,2,4,6]);cv2.setNumThreads(1)
    rows=read_split(ROOT/value['base_config']['dataset'],'val','det')
    validation_signature=read(original_folder/'frozen.json')['val_signature']
    records=[];rec_candidates=[];seen=set()
    for candidate in value['candidates']:
        f=Path(candidate['folder']);sha=digest(f/'onnx/rec.onnx')
        if sha not in seen:seen.add(sha);rec_candidates.append((candidate,sha))
    # First candidate is the published native component selection; stable ties retain it.
    baseline_spec={'name':'published_native','rec_folder':str(original_folder),'rec_sha256':digest(original_folder/'onnx/rec.onnx'),
        'postprocess':runtime['postprocess'],'drop_score':runtime.get('drop_score',0),'layout_rescue':False,'order':0}
    specs=[baseline_spec]
    for candidate,sha in rec_candidates:
        for post in policy['postprocess_candidates']:
            settings={**runtime['postprocess'],**post['updates']}
            for layout in policy['layout_rescue_options']:
                spec={'name':Path(candidate['folder']).parents[1].name+'_'+post['name']+('_layout' if layout else ''),
                    'rec_folder':candidate['folder'],'rec_sha256':sha,'postprocess':settings,
                    'drop_score':runtime.get('drop_score',0),'layout_rescue':layout,'order':len(specs)}
                signature=(sha,json.dumps(settings,sort_keys=True),layout,spec['drop_score'])
                if any((s['rec_sha256'],json.dumps(s['postprocess'],sort_keys=True),s['layout_rescue'],s['drop_score'])==signature for s in specs):continue
                specs.append(spec)
    metadata={'name':name,'policy':policy,'policy_sha256':digest(POLICY),'source_hashes':source_hashes(),
        'review_code_sha256':digest(Path(__file__)),'processor_sha256':digest(PROCESSORS),
        'dataset_fingerprint':value['base_config']['dataset_fingerprint'],'val_signature':validation_signature,
        'original_result_sha256':digest(model_dir/'component_result.json'),'candidate_specs':specs,
        'selection_split':'val','test_used':False,'additional_training_trials':0}
    if (work/'plan.json').exists() and read(work/'plan.json')!=metadata:raise ValueError('Review identity changed')
    save_json(work/'plan.json',metadata)
    detector=PaddlePipeline(original_folder,runtime['resize'],4,postprocess=runtime['postprocess'],drop_score=runtime.get('drop_score',0))
    engines={}
    for spec in specs:
        if spec['rec_sha256'] not in engines:engines[spec['rec_sha256']]=session(Path(spec['rec_folder'])/'onnx/rec.onnx',4)
    pipelines=[]
    for spec in specs:
        pipeline=object.__new__(ReviewedPaddlePipeline)
        pipeline.pre=detector.pre;pipeline.postprocess=spec['postprocess'];pipeline.drop_score=spec['drop_score']
        pipeline.sort=detector.sort;pipeline.cropper=detector.cropper;pipeline.rec=engines[spec['rec_sha256']];pipeline.layout_rescue=spec['layout_rescue']
        pipelines.append(pipeline)
    cache_identity=digest(original_folder/'onnx/det.onnx')[:16]+'_'+hashlib.sha256(json.dumps(runtime['resize'],sort_keys=True).encode()).hexdigest()[:10]
    cache=model_dir/'inference_cache'/cache_identity;cache.mkdir(parents=True,exist_ok=True)
    def get_raw(index,pixels):
        file=cache/f'{index:05d}.npz'
        if file.exists():
            with np.load(file) as data:return [data['prob']],data['shapes']
        raw,shapes=detector.detect_raw(pixels);temporary=file.with_suffix('.pending.npz')
        np.savez_compressed(temporary,prob=raw[0],shapes=shapes);temporary.replace(file)
        return raw,shapes
    def evaluate(stage,indices,selected_orders):
        path=work/f'{stage}.json';ledger=read(path) if path.exists() else {'rows':{},'orders':selected_orders}
        if ledger['orders']!=selected_orders:raise ValueError('Changed review candidate order')
        for count,index in enumerate(indices):
            key=str(index)
            if key in ledger['rows']:continue
            pixels=image(rows[index]['path']);raw=get_raw(index,pixels)
            outputs={str(order):pipelines[order].recognize(pixels,raw) for order in selected_orders}
            ledger['rows'][key]={'reference':rows[index]['text'],'relative':rows[index]['relative'],'outputs':outputs}
            if count%10==0 or count+1==len(indices):
                save_json(path,ledger);save_json(work/'progress.json',{'stage':stage,'completed':len(ledger['rows']),'total':len(indices),'updated':time.time()})
                print('INFERENCE_REVIEW',name,stage,len(ledger['rows']),len(indices),flush=True)
        summary=[]
        for order in selected_orders:
            predictions=[ledger['rows'][str(i)]['outputs'][str(order)]['text'] for i in indices]
            references=[rows[i]['text'] for i in indices]
            summary.append({'order':order,'spec':specs[order],'scores':text_scores(predictions,references)})
        save_json(work/f'{stage}_summary.json',summary)
        return summary,ledger
    pilot_indices=random.Random(policy['pilot_seed']).sample(range(len(rows)),min(policy['pilot_samples'],len(rows)))
    pilot,_=evaluate('pilot',pilot_indices,list(range(len(specs))))
    ranked=[];remaining=pilot[:]
    while remaining and len(ranked)<policy['full_validation_candidates']:
        selected=choose(remaining,len(pilot_indices));ranked.append(selected['order']);remaining=[r for r in remaining if r['order']!=selected['order']]
    full_orders=sorted(set([0,*ranked]));full,ledger=evaluate('full',list(range(len(rows))),full_orders)
    baseline=next(r for r in full if r['order']==0)
    if baseline['scores']!=original_result['scores']:raise ValueError(f'Published baseline failed to reproduce: {baseline["scores"]} != {original_result["scores"]}')
    winner=choose(full,len(rows))
    improves=(winner['order']!=0 and winner['scores']['CER']<baseline['scores']['CER'] and winner['scores']['correct']>=baseline['scores']['correct']-1)
    report={'status':'passed','selection_split':'val','test_used':False,'additional_training_trials':0,
        'policy_sha256':digest(POLICY),'policy':policy,'revision':revision,'plan':str(work/'plan.json'),
        'pilot_samples':len(pilot_indices),'pilot_candidates':len(specs),'full_candidates':len(full),
        'baseline_scores':baseline['scores'],'winner':winner,'improves_baseline':improves,
        'gt_boxes_used_for_inference':False,'input_scope_unchanged':True,'all_extra_calls_included_in_benchmark':True,
        'runtime_source_hashes':source_hashes(),'processor_sha256':digest(PROCESSORS),
        'baseline_model_directory':str(original_folder)}
    selected_result=original_result
    if improves:
        selected=winner['spec'];run=work/'selected';folder=run/name
        cfg=copy.deepcopy(value['base_config']);cfg['run_dir']=run.relative_to(ROOT).as_posix();cfg['prepared_data_dir']='runs/ocr_vnlp/data'
        cfg['trial_context']={'model':name,'trial':'inference_review','attempt':0,'smoke':False,
            'spec':{'selection_split':'val','additional_training_trials':0,'revision':revision}}
        config=run/'profile.json';save_json(config,cfg);(folder/'onnx').mkdir(parents=True,exist_ok=True)
        for file in (original_folder/'onnx').iterdir():
            if file.is_file():shutil.copy2(file,folder/'onnx'/file.name)
        for file in ['rec.onnx','rec.yml']:shutil.copy2(Path(selected['rec_folder'])/'onnx'/file,folder/'onnx'/file)
        post={**selected['postprocess'],'processor_sha256':digest(PROCESSORS)}
        selected_runtime={'family':'paddle_reviewed','resize':runtime['resize'],'postprocess':post,
            'drop_score':selected['drop_score'],'inference_review':{'layout_rescue':selected['layout_rescue'],
                'source_hashes':source_hashes(),'policy_sha256':digest(POLICY),'scope':'image-only preprocessing to final text'}}
        save_json(folder/'onnx/runtime.json',selected_runtime)
        old_frozen=read(original_folder/'frozen.json')
        details=copy.deepcopy(old_frozen['details']);quality=copy.deepcopy(original_result['quality_checks']);quality['inference_review']=report
        details['quality_checks']=quality;details['inference_review']=report
        donor_frozen=read(Path(selected['rec_folder'])/'frozen.json')
        details.setdefault('component_training_configs',{})['rec']=donor_frozen['training_config']
        details['conversion_checks']['rec']=donor_frozen['details']['conversion_checks']
        quality['native_selection_before_inference_review']=copy.deepcopy(original_result['quality_checks'])
        rec_index=next(i for i,c in enumerate(value['candidates']) if Path(c['folder'])==Path(selected['rec_folder']))
        quality['selected']={**quality['selected'],'rec_index':rec_index,'scores':winner['scores'],
            'inference_postprocess':post,'layout_rescue':selected['layout_rescue']}
        quality['epoch0_components_selected']['rec']=bool(value['candidates'][rec_index].get('baseline_only'))
        details['reviewed_rec_source']={'folder':selected['rec_folder'],'onnx_sha256':selected['rec_sha256'],
            'export_provenance':donor_frozen['details']}
        selected_result=copy.deepcopy(original_result);selected_result.update(folder=str(folder),profile=str(config),scores=winner['scores'],quality_checks=quality,inference_review=report)
        selected_result['component_source_folders']=sorted(set([*original_result.get('component_source_folders',[]),selected['rec_folder']]))
        # Validate serialized runtime flags on representative samples; full scores above use the same class.
        from scripts.reviewed_paddle_runtime import pipeline_from_directory
        production=pipeline_from_directory(folder,4)
        for index in pilot_indices[:3]:
            actual=production(image(rows[index]['path']))['text']
            if actual!=ledger['rows'][str(index)]['outputs'][str(winner['order'])]['text']:raise ValueError('Serialized reviewed adapter disagrees')
        report['serialized_runtime_checked']=True
        save_json(folder/'onnx/inference_review.json',report)
        with profile(config):freeze(name,details)
        save_json(work/'selected_result.json',selected_result)
        archive=model_dir/'component_result_before_inference_review.json'
        if not archive.exists():shutil.copy2(model_dir/'component_result.json',archive)
        save_json(model_dir/'component_result.json',selected_result)
    save_json(work/'report.json',report)
    save_json(marker,{'status':'complete','published':False,'selected_result':selected_result,'report':report})
    if publish and improves:
        publish_selected(name,selected_result,model_dir,work,report)
    print('INFERENCE_REVIEW_COMPLETE',name,json.dumps(report),flush=True)
    return selected_result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--publish',action='store_true');a=p.parse_args()
    review(Path(a.request),publish=a.publish)
