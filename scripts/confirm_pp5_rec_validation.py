"""Full validation of retained finetuned PP5 REC; no train/test/publication.

The native review shortlisted only one REC on 128 plates. This checks both
finetuned REC input modes on every validation plate using serialized runtime.
Results remain diagnostic until a separately versioned selection is published.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
NAME='PP-OCRv5_mobile'
STUDY=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/NAME
OUT=ROOT/'runs/ocr_vnlp/audits/paddle_fairness'/NAME/'rec_full_confirmation'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import cv2
    import psutil
    from ocr.config import save_json
    from ocr.data import read_split,split_signature,image
    from ocr.metrics import text_scores
    from ocr.adaptation.common import validate_frozen
    from ocr.adaptation.search import profile
    from scripts.paddle_native_rows_runtime import source_hashes,pipeline_from_directory
    from scripts.pp6_inference_research import set_resources
    from scripts.audit_pp5_validation import wait_memory

    OUT.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1);resources=set_resources()
    baseline=read(STUDY/'component_result.json');canonical=ROOT/'runs/ocr_vnlp'/NAME
    frozen=validate_frozen(NAME)
    assert frozen['details']['val_scores']==baseline['scores']
    source=STUDY/'initial_1/attempt_0'/NAME
    with profile(source.parent/'profile.json'):trained=validate_frozen(NAME)
    cfg=read(ROOT/'configs/ocr/vnlp_training.json');rows=read_split(ROOT/cfg['dataset'],'val','det')
    modes=['dynamic','native_eval_fixed']
    identity={'audit_code_sha256':sha(__file__),'audit_helper_sha256':sha(ROOT/'scripts/audit_pp5_validation.py'),
        'resource_helper_sha256':sha(ROOT/'scripts/pp6_inference_research.py'),
        'runtime_source_hashes':source_hashes(),'baseline_frozen_sha256':sha(canonical/'frozen.json'),
        'trained_frozen_sha256':sha(source/'frozen.json'),'val_signature':split_signature(rows),'modes':modes}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    run=STUDY/'rec_full_confirmation'/key;run.mkdir(parents=True,exist_ok=True)
    manifest={**identity,'run_dir':str(run),'baseline_scores':baseline['scores'],
        'additional_training_trials':0,'test_used':False,'canonical_changed':False,
        'conversion_checks':trained['details']['conversion_checks'],'resources':resources,
        'claim':'Complete retained-REC confirmation, not an exhaustive hyperparameter search or global optimum.'}
    save_json(OUT/'manifest.json',manifest);save_json(run/'manifest.json',manifest)
    results=[]
    for candidate,mode in enumerate(modes):
        wait_memory();target=run/mode/NAME;(target/'onnx').mkdir(parents=True,exist_ok=True)
        for file in (canonical/'onnx').iterdir():
            if file.is_file():shutil.copy2(file,target/'onnx'/file.name)
        for file in ['rec.onnx','rec.yml']:shutil.copy2(source/'onnx'/file,target/'onnx'/file)
        runtime=read(canonical/'onnx/runtime.json');runtime['native_quad_review']['rule']['rec_input_mode']=mode
        save_json(target/'onnx/runtime.json',runtime)
        variant_cfg=copy.deepcopy(cfg);variant_cfg['run_dir']=target.parent.relative_to(ROOT).as_posix()
        variant_cfg['prepared_data_dir']='runs/ocr_vnlp/data'
        variant_cfg['trial_context']={'model':NAME,'trial':'rec_full_confirmation','attempt':0,'smoke':False,
            'spec':{'additional_training_trials':0,'mode':mode,'selection_split':'val'}}
        save_json(target.parent/'profile.json',variant_cfg)
        # Confirm this is a legal isolated VNLP profile before loading engines.
        from ocr.adaptation.common import settings
        with profile(target.parent/'profile.json'):settings()
        engine=pipeline_from_directory(target,4)
        path=run/f'{mode}_validation.json';ledger=read(path) if path.exists() else {'rows':{},'val_signature':split_signature(rows)}
        assert ledger['val_signature']==split_signature(rows)
        for index,row in enumerate(rows):
            if str(index) in ledger['rows']:continue
            if index%20==0:wait_memory()
            value=engine(image(row['path']))
            ledger['rows'][str(index)]={'prediction':value['text'],'reference':row['text'],'relative':row['relative'],'source':value['source']}
            if index%10==0 or index+1==len(rows):
                save_json(path,ledger)
                save_json(OUT/'state.json',{'status':'running','candidate':mode,'candidate_index':candidate+1,'candidates':len(modes),
                    'completed':len(ledger['rows']),'total':len(rows),'progress_percent':round(100*(candidate*len(rows)+len(ledger['rows']))/(len(modes)*len(rows)),2),
                    'pid':os.getpid(),'updated':time.time(),'test_used':False})
        scores=text_scores([ledger['rows'][str(i)]['prediction'] for i in range(len(rows))],[r['text'] for r in rows])
        results.append({'mode':mode,'scores':scores,'folder':str(target),'profile':str(target.parent/'profile.json'),
            'rec_source_folder':str(source),'rec_sha256':sha(source/'onnx/rec.onnx'),'fresh_full_validation_verified':True})
        save_json(run/'candidate_results.json',results);del engine
        import gc
        gc.collect()
    eligible=[r for r in results if r['scores']['CER']<baseline['scores']['CER'] and r['scores']['correct']>=baseline['scores']['correct']-1]
    maximum=max([r['scores']['correct'] for r in eligible],default=0)
    winner=min([r for r in eligible if r['scores']['correct']>=maximum-1],key=lambda r:(r['scores']['CER'],-r['scores']['ACC']),default=None)
    report={'status':'complete','model':NAME,'manifest':manifest,'baseline_scores':baseline['scores'],'full_validation_results':results,
        'recommended_candidate':winner,'improves_baseline':bool(winner),'test_used':False,'additional_training_trials':0,
        'canonical_changed':False,'note':'No promotion in this diagnostic. Candidate needs a versioned publication and benchmark provenance if adopted.'}
    save_json(run/'result.json',report);save_json(OUT/'result.json',report)
    save_json(OUT/'state.json',{'status':'complete','progress_percent':100.,'updated':time.time(),'pid':os.getpid()})
    (OUT/'result.txt').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('PP5_REC_CONFIRMATION_COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        from ocr.config import save_json
        OUT.mkdir(parents=True,exist_ok=True);save_json(OUT/'failure.json',{'error':repr(error),'time':time.time()});raise
