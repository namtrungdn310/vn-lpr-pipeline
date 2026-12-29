"""Read-only PP5 diagnosis: clean validation lines versus deployment crops.

Never trains, promotes a candidate, or reads test. Error-enriched comparisons
are diagnostic and must not be reported as whole-validation performance.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
NAME='PP-OCRv5_mobile'
STUDY=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/NAME
OUT=ROOT/'runs/ocr_vnlp/audits/paddle_fairness'/NAME/'validation_review'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state(phase,done,total):
    from ocr.config import save_json
    save_json(OUT/'state.json',{'phase':phase,'completed':done,'total':total,
        'progress_percent':round(100*done/total,2) if total else 0,
        'pid':os.getpid(),'updated':time.time(),'test_used':False})


def wait_memory():
    from scripts.training_memory_preflight import memory_snapshot
    while True:
        memory=memory_snapshot()
        if memory['available_gib']>=5 and memory['commit_used_gib']/memory['commit_limit_gib']<.86:return
        state('waiting_memory',0,0);time.sleep(15)


def main():
    import cv2
    import numpy as np
    import psutil
    from ocr.config import save_json
    from ocr.data import read_split,image,split_signature
    from ocr.metrics import normalize,text_scores
    from ocr.adaptation.common import validate_frozen
    from ocr.adaptation.search import profile
    from ocr.paddle_suite_runtime import Preprocessor
    from scripts.paddle_native_rows_runtime import configure_rec_input
    from scripts.pp6_inference_research import make_pipeline,research_session,set_resources

    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1);resources=set_resources()
    current=read(STUDY/'component_result.json')
    canonical=ROOT/'runs/ocr_vnlp'/NAME;frozen=validate_frozen(NAME)
    assert frozen['details']['val_scores']==current['scores']
    candidates={}
    for key in ['epoch0','initial_1']:
        folder=STUDY/key/'attempt_0'/NAME
        with profile(folder.parent/'profile.json'):source=validate_frozen(NAME)
        candidates[key]={'folder':str(folder),'rec_sha256':sha(folder/'onnx/rec.onnx'),
            'det_sha256':sha(folder/'onnx/det.onnx'),'conversion_checks':source['details']['conversion_checks']}
    candidates['baseline']={'folder':current['folder'],'rec_sha256':sha(canonical/'onnx/rec.onnx'),
        'det_sha256':sha(canonical/'onnx/det.onnx')}
    cfg=read(ROOT/'configs/ocr/vnlp_training.json')
    plates=read_split(ROOT/cfg['dataset'],'val','det')
    clean=read_split(ROOT/cfg['dataset'],'val','rec')
    native=current['quality_checks']['native_quad_review']
    recorded=read(STUDY/'native_quad_reviews'/native['revision']/'fresh_validation.json')['rows']
    for i,row in enumerate(plates):
        assert (recorded[str(i)]['relative'],recorded[str(i)]['reference'])==(row['relative'],row['text'])
    baseline_scores=text_scores([recorded[str(i)]['prediction'] for i in range(len(plates))],[r['text'] for r in plates])
    assert baseline_scores==current['scores']
    manifest={'model':NAME,'validation_scores':baseline_scores,'val_signature':split_signature(plates),
        'clean_line_signature':split_signature(clean),'canonical_frozen_sha256':sha(canonical/'frozen.json'),
        'audit_code_sha256':sha(__file__),'resources':resources,'candidates':candidates,
        'test_used':False,'additional_training_trials':0,'canonical_changed':False,
        'diagnostic_subset_rule':'All current errors plus 128 seeded correctly recognized controls; never a new full-validation score.'}
    save_json(OUT/'manifest.json',manifest)
    wait_memory()
    recs={k:research_session(Path(candidates[k]['folder'])/'onnx/rec.onnx') for k in ['epoch0','initial_1']}
    preprocessors={}
    clean_predictions={}
    for key in recs:
        for mode in ['dynamic','native_eval_fixed']:
            pre=Preprocessor(candidates[key]['folder'],{})
            configure_rec_input(pre,mode);preprocessors[(key,mode)]=pre;clean_predictions[f'{key}_{mode}']=[]
    clean_records=[]
    for i,row in enumerate(clean):
        if i%100==0:wait_memory();state('clean_line_recognition',i,len(clean))
        pixels=image(row['path']);outputs={}
        for (key,mode),pre in preprocessors.items():
            data=pre.rec_input(pixels);engine=recs[key]
            output=engine.run(None,{engine.get_inputs()[0].name:data})[0]
            if not np.isfinite(output).all():raise ValueError('Nonfinite REC output')
            text,confidence=pre.decoder([output]);label=f'{key}_{mode}';prediction=normalize(text[0])
            clean_predictions[label].append(prediction);outputs[label]={'text':prediction,'confidence':float(confidence[0])}
        clean_records.append({'relative':row['relative'],'reference':row['text'],'outputs':outputs})
        if i%100==0:save_json(OUT/'clean_lines_progress.json',{'completed':i+1,'total':len(clean)})
    clean_scores={k:text_scores(pred,[r['text'] for r in clean]) for k,pred in clean_predictions.items()}
    save_json(OUT/'clean_lines.json',{'scores':clean_scores,'rows':clean_records,'gt_crops_diagnostic_only':True})

    errors=[i for i,r in enumerate(plates) if recorded[str(i)]['prediction']!=r['text']]
    correct=[i for i in range(len(plates)) if i not in set(errors)]
    controls=random.Random(42).sample(correct,min(128,len(correct)));indices=sorted(errors+controls)
    runtime=read(canonical/'onnx/runtime.json');det=research_session(canonical/'onnx/det.onnx')
    pipelines={}
    for rec in ['epoch0','initial_1']:
        for geometry in ['minarea','native_quad']:
            for mode in ['dynamic','native_eval_fixed']:
                key=f'{rec}_{geometry}_{mode}'
                recipe={'rec':rec,'resize':runtime['resize'],'crop_geometry':geometry,'rec_input_mode':mode,
                    'unclip_ratio':runtime['postprocess']['unclip_ratio'],'decoder':'greedy'}
                pipelines[key]=make_pipeline(recipe,candidates,det,recs[rec])
    baseline_key='epoch0_minarea_'+runtime['native_quad_review']['rule']['rec_input_mode']
    subset=[]
    for n,index in enumerate(indices):
        if n%10==0:wait_memory();state('deployment_crop_comparison',n,len(indices))
        row=plates[index];pixels=image(row['path']);raw=pipelines[baseline_key].detect_raw(pixels);outputs={}
        for key,pipeline in pipelines.items():
            result=pipeline.recognize(pixels,raw)
            outputs[key]={'text':result['text'],'source':result['source'],
                'native_text':result['native_text'],'decoded_lines':copy.deepcopy(pipeline.records),
                'native_crop_count':pipeline.native_crop_count,'boxes':result['boxes'],
                'suppressed_native_lines':result.get('suppressed_native_lines',[])}
        assert outputs[baseline_key]['text']==recorded[str(index)]['prediction'],f'Serialized baseline mismatch at {index}'
        subset.append({'index':index,'relative':row['relative'],'reference':row['text'],
            'baseline_error':index in errors,'outputs':outputs})
        if n%10==0:save_json(OUT/'deployment_crops.json',{'rows':subset,'diagnostic_subset_only':True})
    save_json(OUT/'deployment_crops.json',{'rows':subset,'diagnostic_subset_only':True})
    comparison={}
    for key in pipelines:
        recovered=sum(r['baseline_error'] and r['outputs'][key]['text']==r['reference'] for r in subset)
        regressions=sum(not r['baseline_error'] and r['outputs'][key]['text']!=r['reference'] for r in subset)
        comparison[key]={'recovered_of_current_errors':recovered,'introduced_errors_on_128_controls':regressions,
            'subset_scores_not_full_validation':text_scores([r['outputs'][key]['text'] for r in subset],[r['reference'] for r in subset])}
    report={'status':'complete','model':NAME,'current_full_validation_scores':baseline_scores,
        'clean_line_scores_diagnostic_only':clean_scores,'baseline_error_plates':len(errors),
        'clean_line_count':len(clean),'correct_controls':len(controls),'deployment_comparison_diagnostic_only':comparison,
        'test_used':False,'additional_training_trials':0,'canonical_changed':False,
        'baseline_replayed_exactly_on_subset':True,'resources':resources,'manifest':str(OUT/'manifest.json')}
    save_json(OUT/'result.json',report);state('complete',1,1)
    summary='PP-OCRv5_mobile validation diagnosis complete.\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n'
    (OUT/'result.txt').write_text(summary,encoding='utf-8');print('PP5_AUDIT_COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        from ocr.config import save_json
        OUT.mkdir(parents=True,exist_ok=True);save_json(OUT/'failure.json',{'error':repr(error),'time':time.time()});raise
