"""Resumable validation-only review of Tiny/LPRNet before seven-model timing."""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
POLICY=ROOT/'configs/ocr/vnlp_final_review.json'
OUT=ROOT/'runs/ocr_vnlp/research/tail_validation_review'
from scripts.vnlp_tail_runtime import sha,sources


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def identity():return {'policy':sha(POLICY),'code':sha(__file__),'runtime':sources()}


def run_directory():
    from ocr.config import save_json
    key=digest(identity())[:16];run=OUT/key;run.mkdir(parents=True,exist_ok=True)
    save_json(OUT/'active.json',{'run_dir':str(run),'identity':identity()});return run


def state(run,model,phase,done=0,total=0,**extra):
    from ocr.config import save_json
    value={'status':'running','model':model,'phase':phase,'completed':done,'total':total,
        'progress_percent':round(100*done/total,2) if total else 0.,'updated':time.time(),'pid':os.getpid(),**extra}
    save_json(run/'state.json',value)
    if model:
        work=run/model;work.mkdir(exist_ok=True)
        save_json(work/'state.json',value)
        (work/'progress.txt').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def memory(run,model):
    from scripts.training_memory_preflight import memory_snapshot
    while True:
        value=memory_snapshot()
        if value['available_gib']>=5 and value['commit_used_gib']/value['commit_limit_gib']<.85:return
        state(run,model,'waiting_memory',memory=value);time.sleep(15)


def registry(model):
    from ocr.adaptation.common import validate_frozen
    from ocr.adaptation.search import profile
    base=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/model;result={}
    for trial in (['epoch0','initial_1','initial_2'] if model=='PP-OCRv6_tiny' else ['initial_1','initial_2']):
        folder=base/trial/'attempt_0'/model
        with profile(folder.parent/'profile.json'):frozen=validate_frozen(model)
        result[trial]={'folder':str(folder),'frozen_sha256':sha(folder/'frozen.json'),
            'conversion_checks':frozen['details'].get('conversion_checks'),'training_config':frozen['training_config']}
    if model=='PP-OCRv6_tiny':
        native=next(base.glob('native_quad_reviews/*/selected/PP-OCRv6_tiny'))
        result['baseline']={'folder':str(native)};result['guarded']={'folder':str(ROOT/'runs/ocr_vnlp'/model)}
    return result


def stage(run,model,recipe,models):
    from ocr.config import save_json
    from scripts.vnlp_tail_runtime import pipeline_from_directory
    key=digest(recipe)[:16]
    target=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/model/'tail_review'/run.name/key/model
    (target/'onnx').mkdir(parents=True,exist_ok=True)
    canonical=ROOT/'runs/ocr_vnlp'/model
    for file in (canonical/'onnx').iterdir():
        if file.is_file():shutil.copy2(file,target/'onnx'/file.name)
    runtime=read(canonical/'onnx/runtime.json')
    if model=='LPRNet_VN':shutil.copy2(Path(models[recipe['checkpoint']]['folder'])/'onnx/model.onnx',target/'onnx/model.onnx')
    else:
        if recipe['style']=='native':runtime=read(Path(models['baseline']['folder'])/'onnx/runtime.json')
        for task in ['det','rec']:
            for file in [f'{task}.onnx',f'{task}.yml']:
                shutil.copy2(Path(models[recipe[task]]['folder'])/'onnx'/file,target/'onnx'/file)
        runtime['resize']=recipe['resize'];runtime['postprocess']['unclip_ratio']=recipe['unclip_ratio']
    runtime['family']='vnlp_tail_review';runtime['tail_review']={'model':model,'recipe':recipe,'source_hashes':sources()}
    save_json(target/'onnx/runtime.json',runtime)
    return target,pipeline_from_directory(target,4)


def full(run,model,recipe,models,rows):
    from ocr.config import save_json
    from ocr.metrics import text_scores
    from ocr.data import image,split_signature
    work=run/model;key=digest(recipe)[:16];path=work/f'full_{key}.json'
    ledger=read(path) if path.exists() else {'rows':{},'val_signature':split_signature(rows)}
    if ledger['val_signature']!=split_signature(rows):raise ValueError('Tail full-validation identity changed')
    memory(run,model);folder,pipeline=stage(run,model,recipe,models)
    for index,row in enumerate(rows):
        if str(index) in ledger['rows']:continue
        if index%20==0:memory(run,model)
        value=pipeline(image(row['path']));ledger['rows'][str(index)]={'prediction':value['text'],'reference':row['text'],'relative':row['relative']}
        if index%10==0 or index+1==len(rows):
            save_json(path,ledger);state(run,model,'fresh_full_validation',len(ledger['rows']),len(rows),recipe=recipe)
    score=text_scores([ledger['rows'][str(i)]['prediction'] for i in range(len(rows))],[r['text'] for r in rows])
    return {'recipe':recipe,'scores':score,'directory':str(folder),'adapter':'canonical',
        'validation_ledger':str(path),'validation_ledger_sha256':sha(path),
        'fresh_full_validation_verified':True,'files':{p.name:sha(p) for p in (folder/'onnx').iterdir() if p.is_file()}}


def tiny_evaluate(run,phase,recipes,models,rows,indices):
    import numpy as np
    from ocr.config import save_json
    from ocr.metrics import text_scores
    from ocr.data import image
    from scripts.pp6_inference_research import research_session
    from scripts.vnlp_tail_runtime import configure_tiny
    model='PP-OCRv6_tiny';work=run/model;work.mkdir(exist_ok=True)
    path=work/f'{phase}.json';ledger=read(path) if path.exists() else {'rows':{}}
    groups={}
    for recipe in recipes:groups.setdefault((recipe['det'],digest(recipe['resize'])),[]).append(recipe)
    total=len(indices)*len(recipes)
    for group in groups.values():
        memory(run,model);detkey=group[0]['det'];det=research_session(Path(models[detkey]['folder'])/'onnx/det.onnx')
        recs={k:research_session(Path(models[k]['folder'])/'onnx/rec.onnx') for k in set(r['rec'] for r in group)}
        pipelines={digest(r)[:16]:configure_tiny(r,models,det,recs[r['rec']]) for r in group}
        detsha=sha(Path(models[detkey]['folder'])/'onnx/det.onnx')
        resizehash=hashlib.sha256(json.dumps(group[0]['resize'],sort_keys=True).encode()).hexdigest()[:10]
        cache=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/model/'inference_cache'/f'{detsha[:16]}_{resizehash}';cache.mkdir(parents=True,exist_ok=True)
        for n,index in enumerate(indices):
            pending=[(key,p) for key,p in pipelines.items() if str(index) not in ledger['rows'].get(key,{})]
            if not pending:continue
            if n%16==0:memory(run,model)
            pixels=image(rows[index]['path']);cached=cache/f'{index:05d}.npz'
            if cached.exists():
                with np.load(cached) as value:raw=([value['prob']],value['shapes'])
            else:
                raw=pending[0][1].detect_raw(pixels);tmp=cached.with_suffix('.pending.npz');np.savez_compressed(tmp,prob=raw[0][0],shapes=raw[1]);tmp.replace(cached)
            for key,pipeline in pending:ledger['rows'].setdefault(key,{})[str(index)]=pipeline.recognize(pixels,raw)['text']
            if n%16==0 or n+1==len(indices):
                save_json(path,ledger);state(run,model,phase,sum(len(v) for v in ledger['rows'].values()),total)
        del det,recs,pipelines;gc.collect()
    results=[{'recipe':r,'scores':text_scores([ledger['rows'][digest(r)[:16]][str(i)] for i in indices],[rows[i]['text'] for i in indices])} for r in recipes]
    save_json(work/f'{phase}_summary.json',results)
    return sorted(results,key=lambda r:(-r['scores']['correct'],r['scores']['CER']))


def tiny(run,rows,models,policy):
    canonical=ROOT/'runs/ocr_vnlp/PP-OCRv6_tiny';runtime=read(canonical/'onnx/runtime.json')
    base={'det':'epoch0','rec':'epoch0','style':'guarded','crop_geometry':'minarea','rec_input_mode':'dynamic',
        'resize':runtime['resize'],'unclip_ratio':runtime['postprocess']['unclip_ratio']}
    recipes=[]
    for det in ['epoch0','initial_1','initial_2']:
        for rec in ['epoch0','initial_1','initial_2']:
            for mode in ['dynamic','native_eval_fixed']:
                for style in ['guarded','native']:recipes.append({**base,'det':det,'rec':rec,'rec_input_mode':mode,'style':style})
    indices=random.Random(policy['seed']).sample(range(len(rows)),min(policy['confirmation_samples'],len(rows)))
    pilot=indices[:policy['pilot_samples']]
    first=tiny_evaluate(run,'checkpoint_pilot',recipes,models,rows,pilot)
    extended=[r['recipe'] for r in first[:3]]
    for r in first[:3]:
        extended.extend([{**r['recipe'],'crop_geometry':'native_quad'},
            {**r['recipe'],'resize':{'resize_long':960}}])
    extended=list({digest(r):r for r in [base,*extended]}.values())
    second=tiny_evaluate(run,'geometry_pilot',extended,models,rows,pilot)
    confirmed=tiny_evaluate(run,'confirmation',[r['recipe'] for r in second[:policy['confirmation_candidates']]],models,rows,indices)
    return [r['recipe'] for r in confirmed[:policy['full_validation_candidates']]],base


def tiny_clean_rec_diagnostic(run,models,dataset):
    """GT line crops diagnose REC only; never used as deployed plate scores."""
    import numpy as np
    from ocr.config import save_json
    from ocr.data import read_split,image
    from ocr.metrics import normalize,text_scores
    from ocr.paddle_suite_runtime import Preprocessor
    from scripts.paddle_native_rows_runtime import configure_rec_input
    from scripts.pp6_inference_research import research_session
    work=run/'PP-OCRv6_tiny';path=work/'clean_rec_diagnostic.json'
    if path.exists():return read(path)
    rows=read_split(dataset,'val','rec');results=[]
    for key in ['epoch0','initial_1','initial_2']:
        memory(run,'PP-OCRv6_tiny');engine=research_session(Path(models[key]['folder'])/'onnx/rec.onnx')
        pres={mode:Preprocessor(models[key]['folder'],{}) for mode in ['dynamic','native_eval_fixed']}
        for mode,pre in pres.items():configure_rec_input(pre,mode)
        predictions={mode:[] for mode in pres}
        for index,row in enumerate(rows):
            if index%100==0:memory(run,'PP-OCRv6_tiny');state(run,'PP-OCRv6_tiny',f'clean_rec_{key}',index,len(rows))
            pixels=image(row['path'])
            for mode,pre in pres.items():
                output=engine.run(None,{engine.get_inputs()[0].name:pre.rec_input(pixels)})[0]
                if not np.isfinite(output).all():raise ValueError('Nonfinite Tiny clean REC output')
                text,_=pre.decoder([output]);predictions[mode].append(normalize(text[0]))
        for mode,pred in predictions.items():results.append({'checkpoint':key,'mode':mode,'scores':text_scores(pred,[r['text'] for r in rows])})
        del engine;gc.collect()
    report={'gt_line_crops_diagnostic_only':True,'test_used':False,'results':results}
    save_json(path,report);return report


def lpr(run,rows,models):
    import numpy as np
    from ocr.config import save_json
    from ocr.data import image
    from ocr.metrics import text_scores
    from scripts.pp6_inference_research import research_session
    from scripts.vnlp_tail_runtime import lpr_data,lpr_decode
    model='LPRNet_VN';work=run/model;work.mkdir(exist_ok=True);runtime=read(ROOT/'runs/ocr_vnlp'/model/'onnx/runtime.json')
    predictions={};diagnostic={'nonfinite_logits':0,'ctc_infeasible_labels':0,'output_timesteps':set()}
    for checkpoint in models:
        memory(run,model);engine=research_session(Path(models[checkpoint]['folder'])/'onnx/model.onnx')
        for mode in ['trained','raw','trim3','pad3']:
            path=work/f'{checkpoint}_{mode}_predictions.json';ledger=read(path) if path.exists() else {'rows':{}}
            recipes=[{'checkpoint':checkpoint,'input_mode':mode,'decoder':decoder} for decoder in ['greedy','beam5']]
            for index,row in enumerate(rows):
                if str(index) in ledger['rows']:continue
                if index%100==0:memory(run,model);state(run,model,f'{checkpoint}_{mode}',index,len(rows))
                data=lpr_data(image(row['path']),runtime,recipes[0]);output=engine.run(None,{engine.get_inputs()[0].name:data})[0]
                if not np.isfinite(output).all():raise ValueError('Nonfinite LPRNet validation')
                steps=output.shape[-1];diagnostic['output_timesteps'].add(steps)
                if mode=='trained' and len(row['text'])+sum(a==b for a,b in zip(row['text'],row['text'][1:]))>steps:diagnostic['ctc_infeasible_labels']+=1
                ledger['rows'][str(index)]={r['decoder']:lpr_decode(output,runtime['chars'],r['decoder']) for r in recipes}
                if index%100==0 or index+1==len(rows):save_json(path,ledger)
            for recipe in recipes:
                scores=text_scores([ledger['rows'][str(i)][recipe['decoder']] for i in range(len(rows))],[r['text'] for r in rows])
                predictions[digest(recipe)]={'recipe':recipe,'scores':scores}
        del engine;gc.collect()
    diagnostic['output_timesteps']=sorted(diagnostic['output_timesteps'])
    save_json(work/'ctc_diagnostic.json',diagnostic);results=sorted(predictions.values(),key=lambda r:(-r['scores']['correct'],r['scores']['CER']))
    save_json(work/'all_retained_results.json',results)
    maximum=results[0]['scores']['correct']
    eligible=sorted([r for r in results if r['scores']['correct']>=maximum-1],key=lambda r:(r['scores']['CER'],-r['scores']['ACC']))
    return [r['recipe'] for r in eligible[:2]],{'checkpoint':'initial_2','input_mode':'trained','decoder':'greedy'}


def review():
    from ocr.config import save_json
    from ocr.data import read_split,split_signature
    from ocr.adaptation.common import validate_frozen
    from ocr.paddle_suite_state import model_lock
    from scripts.pp6_inference_research import set_resources
    from scripts.study_paddle_native_rows import better
    policy=read(POLICY)
    if policy['selection_split']!='val' or policy['test_used_for_selection'] or policy['additional_training_trials']:raise ValueError('Invalid final review scope')
    run=run_directory();cfg=read(ROOT/'configs/ocr/vnlp_training.json');rows=read_split(ROOT/cfg['dataset'],'val','det')
    import cv2
    cv2.setNumThreads(1);resources=set_resources(production=True)
    with model_lock(run/'review'):
        if (run/'result.json').exists():return read(run/'result.json')
        for m in cfg['models']:validate_frozen(m['name'])
        reports={}
        for model in policy['models_to_review']:
            work=run/model;work.mkdir(exist_ok=True)
            if (work/'result.json').exists():reports[model]=read(work/'result.json');continue
            baseline=read(ROOT/'runs/ocr_vnlp'/model/'selection.json')['val_scores'];models=registry(model)
            save_json(work/'manifest.json',{'identity':identity(),'policy':policy,'model':model,'registry':models,'baseline_scores':baseline,
                'val_signature':split_signature(rows),'resources':resources,'test_used':False})
            if model=='PP-OCRv6_tiny':tiny_clean_rec_diagnostic(run,models,ROOT/cfg['dataset'])
            candidates,base=tiny(run,rows,models,policy) if model=='PP-OCRv6_tiny' else lpr(run,rows,models)
            replay=full(run,model,base,models,rows)
            if replay['scores']!=baseline:raise ValueError('Full baseline replay differs: '+model)
            results=[replay]
            for recipe in candidates:
                if recipe!=base:results.append(full(run,model,recipe,models,rows));gc.collect()
            eligible=[r for r in results if better(r['scores'],baseline)]
            maximum=max([r['scores']['correct'] for r in eligible],default=0)
            winner=min([r for r in eligible if r['scores']['correct']>=maximum-1],key=lambda r:(r['scores']['CER'],-r['scores']['ACC']),default=None)
            selected=winner or {'directory':str(ROOT/'runs/ocr_vnlp'/model),'adapter':'canonical','scores':baseline}
            report={'status':'complete','model':model,'identity':identity(),'baseline_scores':baseline,'selected':selected,
                'improves_baseline':bool(winner),'full_results':results,'test_used':False,'additional_training_trials':0,
                'val_signature':split_signature(rows),'claim':policy['claim']}
            save_json(work/'result.json',report);reports[model]=report;state(run,model,'complete',1,1)
        result={'status':'complete','identity':identity(),'reports':reports,'test_used':False,'additional_training_trials':0}
        save_json(run/'result.json',result);return result


def run_controller():
    from ocr.config import save_json
    from ocr.paddle_suite_state import model_lock
    run=run_directory()
    with model_lock(run/'controller'):
        try:
            review()
            from scripts.vnlp_final_registry import registry as final_registry
            save_json(run/'final_seven_selection.json',final_registry())
            save_json(ROOT/'runs/ocr_vnlp/research/paper_vietlpr/state.json',{'status':'final_paper_benchmark','pid':os.getpid(),'updated':time.time(),'tail_review':str(run)})
            with (run/'benchmark.log').open('ab') as log:
                subprocess.run([str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-u','-B',str(ROOT/'scripts/vietlpr_paper_benchmark.py'),'run'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,
                    env={**os.environ,'PYTHONIOENCODING':'utf-8'},creationflags=subprocess.CREATE_NO_WINDOW)
            save_json(ROOT/'runs/ocr_vnlp/research/paper_vietlpr/state.json',{'status':'complete','pid':os.getpid(),'updated':time.time(),'tail_review':str(run)})
        except BaseException as error:
            save_json(run/'failure.json',{'error':repr(error),'time':time.time()});raise


def start():
    import psutil
    from ocr.config import save_json
    from ocr.paddle_suite_state import model_lock
    run=run_directory()
    with model_lock(run/'launch'):
        p=run/'process.json'
        if p.exists():
            old=read(p)
            try:
                proc=psutil.Process(old['pid'])
                if abs(proc.create_time()-old['create_time'])<.01 and 'vnlp_tail_review.py' in ' '.join(proc.cmdline()):return old
            except psutil.NoSuchProcess:pass
        if (ROOT/'runs/ocr_vnlp/research/paper_vietlpr/state.json').exists() and read(ROOT/'runs/ocr_vnlp/research/paper_vietlpr/state.json').get('status')=='complete':return {'status':'complete','run_dir':str(run)}
        with (run/'review.log').open('ab') as log:
            proc=subprocess.Popen([str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-u','-B',str(Path(__file__)),'run'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env={**os.environ,'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS)
        value={'pid':proc.pid,'create_time':psutil.Process(proc.pid).create_time(),'run_dir':str(run)};save_json(p,value);return value


def ensure_complete():
    run=run_directory()
    if not (run/'result.json').exists():raise ValueError('Tiny/LPRNet additional validation review is incomplete: '+str(run/'state.json'))
    result=read(run/'result.json')
    if result['identity']!=identity() or result['test_used'] or result['status']!='complete':raise ValueError('Tail review identity/scope differs')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['start','run','review']);args=parser.parse_args()
    if args.action=='start':print(json.dumps(start()))
    elif args.action=='review':review()
    else:run_controller()
