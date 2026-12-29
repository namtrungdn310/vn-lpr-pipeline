"""Bounded VietLPR study, resumable GPU jobs, then automatic seven-model resume."""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
OUT=ROOT/'runs/ocr_vnlp/research/paper_vietlpr'
PLAN=ROOT/'configs/ocr/vietlpr_paper_research.json'
TRAIN=ROOT/'.venv-train-torch/Scripts/python.exe'
CPU=ROOT/'.venv-benchmark/Scripts/python.exe'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path,value):
    from ocr.config import save_json
    save_json(path,value)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state(**kwargs):
    save(OUT/'state.json',{'updated':time.time(),'pid':os.getpid(),**kwargs})


def child(arguments,log, *, guard=False):
    """No console windows; a whole child tree is owned and guarded by this job."""
    import psutil
    from scripts.paddle_training_worker import memory_status,unsafe_memory
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    retries=0
    while True:
        with log.open('a',encoding='utf-8') as stream:
            process=subprocess.Popen([str(a) for a in arguments],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONUNBUFFERED':'1'})
            strikes=0;stopped=False
            try:
                while process.poll() is None:
                    if guard:
                        memory=memory_status();save(OUT/'memory_live.json',memory)
                        strikes=strikes+1 if unsafe_memory(memory) else 0
                        if strikes>=3:
                            owned=psutil.Process(process.pid)
                            for c in owned.children(recursive=True):
                                try:c.kill()
                                except psutil.NoSuchProcess:pass
                            owned.kill();process.wait();stopped=True;break
                    time.sleep(5)
            except BaseException:
                try:
                    owned=psutil.Process(process.pid)
                    for c in owned.children(recursive=True):
                        try:c.kill()
                        except psutil.NoSuchProcess:pass
                    owned.kill();process.wait()
                except psutil.NoSuchProcess:pass
                raise
        if stopped and retries<3:
            retries+=1;state(status='waiting_memory',retry=retries,log=str(log))
            for _ in range(120):
                if not unsafe_memory(memory_status()):break
                time.sleep(5)
            continue
        if process.returncode:raise RuntimeError(f'Child exited {process.returncode}; see {log}')
        return


def recipe_config(plan,spec,seed,*,smoke=False):
    from ocr.config import load_config
    cfg=load_config('vietlpr_v2')
    smoke_revision=hashlib.sha256((ROOT/'scripts/vietlpr_research_train.py').read_bytes()+(ROOT/'scripts/vietlpr_research_runtime.py').read_bytes()).hexdigest()[:10]
    run=(OUT/'preflight'/smoke_revision if smoke else OUT/'trials')/spec['name']/f'seed_{seed}'
    cfg.update(dataset=str((ROOT/'data/prepared/vn-plate-dataset_vnlp').resolve()),run_dir=str(run.resolve()),
        seed=seed,dataset_fingerprint=plan['dataset_fingerprint'])
    cfg['model'].update(spec['model_updates'])
    cfg['train'].update(det_epochs=2 if smoke else plan['epochs_per_task'],rec_epochs=2 if smoke else plan['epochs_per_task'],
        det_lr=plan['det_lr'],rec_lr=plan['rec_lr'],det_batch=plan['det_batch'],rec_batch=plan['rec_batch'])
    cfg['research']={'name':plan['name'],'recipe':spec['name'],'category':spec['category'],
        'selection_interval':1 if smoke else plan['checkpoint_selection_interval'],'smoke':smoke,
        'geometry':'physical_image_corner_order_v1','selection':'whole_plate_CER_then_ACC',
        'early_stopping':False}
    path=run/'train_config.json';cfg['config_path']=str(path.resolve())
    if path.is_file() and read(path)!=cfg:raise ValueError(f'Changed trial config: {path}')
    save(path,cfg)
    return path,cfg


def train_trial(plan,spec,seed,*,smoke=False):
    config,cfg=recipe_config(plan,spec,seed,smoke=smoke);run=Path(cfg['run_dir'])
    complete=run/'complete.json'
    if complete.is_file():return read(complete)
    state(status='preflight' if smoke else 'training',recipe=spec['name'],seed=seed,trial_dir=str(run))
    for task in ('det','rec'):
        if not (run/f'{task}_complete.json').is_file():
            args=[TRAIN,ROOT/'scripts/vietlpr_research_train.py','--config',config,'--task',task]
            if smoke:args+=['--smoke']
            child(args,run/f'{task}.log',guard=True)
    state(status='export_validation',recipe=spec['name'],seed=seed,trial_dir=str(run))
    child([TRAIN,Path(__file__),'evaluate','--config',config],run/'evaluation.log',guard=True)
    return read(complete)


def evaluate(config):
    import cv2
    from ocr.config import load_config
    from ocr.cpu_protocol import apply
    from ocr.data import image,read_split
    from ocr.export import export
    from ocr.metrics import normalize,text_scores
    from scripts.vietlpr_research_runtime import GeometryLPR
    protocol=apply();cv2.setNumThreads(1)
    cfg=load_config(config);run=Path(cfg['run_dir']);folder=export(cfg)
    save(folder/'runtime.json',{'family':'vietlpr','research_adapter':'scripts.vietlpr_research_runtime.GeometryLPR',
        'geometry_revision':'physical_image_corner_order_v1',
        'warning':'The original seven-model runtime does not implement this research adapter; use lpr_infer.py.'})
    # Make the export's own LPR class implement the corrected crop without modifying source files.
    import inspect
    from scripts.vietlpr_research_runtime import ordered_quad
    with (folder/'lpr_infer.py').open('a',encoding='utf-8') as stream:
        stream.write('\n'+inspect.getsource(ordered_quad)+'\n'
                     '_original_crop = LPR.crop\n_original_detect = LPR.detect\n'
                     'def _ordered_crop(self, img, quad):\n    return _original_crop(self, img, ordered_quad(quad))\n'
                     'def _ordered_detect(self, img):\n'
                     '    result=[]\n    for quad,score in _original_detect(self,img):\n'
                     '        try: result.append((ordered_quad(quad),score))\n'
                     '        except ValueError: continue\n    return result\n'
                     'LPR.crop = _ordered_crop\nLPR.detect = _ordered_detect\n')
    infer=GeometryLPR(str(folder/'det.onnx'),str(folder/'rec.onnx'),str(folder/'lpr_config.json'),threads=4)
    rows=read_split(cfg['dataset'],'val','det');predictions=[normalize(infer(image(r['path']))['plate']) for r in rows]
    scores=text_scores(predictions,[r['text'] for r in rows])
    import importlib.util
    module_spec=importlib.util.spec_from_file_location('_research_deploy_export',folder/'lpr_infer.py')
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    standalone=module.LPR(str(folder/'det.onnx'),str(folder/'rec.onnx'),str(folder/'lpr_config.json'),threads=4)
    for index in [0, min(292,len(rows)-1),len(rows)-1]:
        if normalize(standalone(image(rows[index]['path']))['plate'])!=predictions[index]:raise ValueError('Standalone deployment adapter disagrees')
    save(run/'predictions.json',[{'relative':r['relative'],'reference':r['text'],'prediction':p} for r,p in zip(rows,predictions)])
    tasks={t:read(run/f'{t}_history.json')[-1] for t in ('det','rec')}
    record={'status':'complete','recipe':cfg['research']['recipe'],'category':cfg['research']['category'],'seed':cfg['seed'],
        'scores':scores,'selection_split':'val','test_used':False,'smoke_only':cfg['research']['smoke'],
        'run_dir':str(run),'onnx_sha256':{t:digest(folder/f'{t}.onnx') for t in ('det','rec')},
        'onnx_bytes':sum((folder/f'{t}.onnx').stat().st_size for t in ('det','rec')),
        'export_parity':read(folder/'export_check.json'),'final_epoch_diagnostics':tasks,'cpu_protocol':protocol}
    record['standalone_adapter_checked']=True
    save(run/'complete.json',record);print('RESEARCH_TRIAL_COMPLETE',json.dumps(record),flush=True)


def verify(plan):
    import psutil
    from ocr.adaptation.search import study
    from ocr.paddle_suite_state import model_lock
    from scripts.training_memory_preflight import check
    from scripts.vnlp_user_selection import reuse_user_pin
    check();reuse_user_pin()
    if study()[2]!=plan['original_study_id']:raise ValueError('Original seven-model identity changed')
    manifest=read(ROOT/'data/prepared/vn-plate-dataset_vnlp/manifest.json')
    if manifest['content_fingerprint']!=plan['dataset_fingerprint']:raise ValueError('Dataset changed')
    integrity=read(OUT/'split_integrity.json')
    if any(integrity['overlap_counts'].values()):raise ValueError('Split integrity failed')
    for process in psutil.process_iter(['pid','cmdline']):
        command=' '.join(process.info['cmdline'] or [])
        if process.pid!=os.getpid() and process.name().lower().startswith('python') and ('ocr.adaptation.search' in command or 'paddle_training_worker.py' in command or 'vietlpr_research_train.py' in command):
            raise RuntimeError('Original training is still active; do not compete for its GPU')


def freeze_plan(plan):
    from ocr.adaptation.common import code_signature
    files=['scripts/vietlpr_research_train.py','scripts/vietlpr_research_runtime.py','scripts/vietlpr_paper_workflow.py','scripts/vietlpr_paper_benchmark.py','scripts/quiet_python_module.py','configs/ocr/vietlpr_paper_research.json']
    identity={'plan':plan,'original_code_signature':code_signature(),'research_code_sha256':{f:digest(ROOT/f) for f in files}}
    path=OUT/'frozen_plan.json'
    if path.is_file() and read(path)!=identity:raise ValueError('Frozen research code/plan changed; create a new study instead of ambiguous resume')
    save(path,identity)


def resume_suite():
    plan=read(PLAN)
    from ocr.adaptation.search import study
    if study()[2]!=plan['original_study_id']:raise ValueError('Refuse resume under changed original protocol')
    from scripts.vnlp_user_selection import reuse_user_pin
    reuse_user_pin()
    for name in ['PP-OCRv4_mobile','PP-OCRv6_small','PP-OCRv5_mobile','PP-OCRv6_tiny','LPRNet_VN']:
        state(status='resuming_seven_models',model=name)
        child([TRAIN,ROOT/'scripts/quiet_python_module.py','ocr.adaptation.search','--model',name],OUT/'resume_suite.log',guard=True)
    child([TRAIN,ROOT/'scripts/quiet_python_module.py','ocr.adaptation.search','--finalize'],OUT/'resume_suite.log')
    save(OUT/'seven_models_resumed_complete.json',{'status':'complete','study_id':plan['original_study_id']})


def run(preflight_only=False):
    from ocr.paddle_suite_state import model_lock
    plan=read(PLAN);verify(plan)
    error=None
    with model_lock(OUT/'controller'):
        try:
            with model_lock(ROOT/'runs/ocr_vnlp/automation'):
                for spec in plan['pilots']:train_trial(plan,spec,42,smoke=True)
                if preflight_only:
                    state(status='preflight_passed');return
                freeze_plan(plan)
                pilots=[train_trial(plan,spec,42) for spec in plan['pilots']]
                originals=[r for r in pilots if r['category']=='original_architecture']
                winner=min(originals,key=lambda r:(r['scores']['CER'],-r['scores']['ACC']))['recipe']
                chosen=[s for s in plan['pilots'] if s['name'] in (winner,'v1_fpn64')]
                save(OUT/'replication_selection.json',{'original_recipe':winner,'minor_recipe':'v1_fpn64',
                    'pilot_seed':42,'confirmatory_seeds':plan['seeds'][1:],'selection_split':'val','test_used':False})
                results=pilots[:]
                for seed in plan['seeds'][1:]:
                    for spec in chosen:results.append(train_trial(plan,spec,seed))
                candidates=sorted(results,key=lambda r:(r['scores']['CER'],-r['scores']['ACC']))
                save(OUT/'research_complete.json',{'status':'complete','selection_split':'val','test_used':False,
                    'results':results,'best_observed':candidates[0],'original_canonical_pin_preserved':True,
                    'claim':plan['claim'],'final_test_gate':'Lock all research selections and finish all seven models before notebook 10 test evaluation.'})
        except Exception as exc:
            error=repr(exc);save(OUT/'failure.json',{'error':error,'traceback':traceback.format_exc(),'time':time.time()})
            if preflight_only:raise
        # Automatic hand-back is outside the research GPU lock, including on a research error.
        if plan['resume_seven_models_afterward']:
            try:resume_suite()
            except Exception as exc:
                state(status='resume_needs_attention',research_error=error,error=repr(exc));raise
        if error is None:
            state(status='final_paper_benchmark')
            try:child([CPU,ROOT/'scripts/vietlpr_paper_benchmark.py','run'],OUT/'paper_benchmark.log')
            except Exception as exc:
                state(status='benchmark_needs_attention',error=repr(exc));raise
        state(status='complete' if error is None else 'research_failed_seven_models_completed',research_error=error)


def start():
    import psutil
    from ocr.paddle_suite_state import model_lock
    OUT.mkdir(parents=True,exist_ok=True)
    with model_lock(OUT/'launch'):
        pointer=OUT/'controller_process.json'
        if pointer.is_file():
            old=read(pointer)
            try:
                process=psutil.Process(old['pid'])
                if abs(process.create_time()-old['create_time'])<.01 and 'vietlpr_paper_workflow.py' in ' '.join(process.cmdline()):return old
            except psutil.NoSuchProcess:pass
        if (OUT/'state.json').is_file() and read(OUT/'state.json')['status']=='complete':
            return {'status':'already_complete','state_file':str(OUT/'state.json')}
        with (OUT/'controller.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen([str(TRAIN),str(Path(__file__)),'run'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS if os.name=='nt' else 0,
                env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONUNBUFFERED':'1'})
        record={'pid':process.pid,'create_time':psutil.Process(process.pid).create_time(),'log':str(OUT/'controller.log')}
        save(pointer,record);return record


def monitor():
    from IPython.display import display,HTML
    import html
    handle=display(HTML('Đang đọc tiến độ nghiên cứu VietLPR…'),display_id=True)
    try:
        while True:
            current=read(OUT/'state.json') if (OUT/'state.json').is_file() else {'status':'starting'}
            progress={};trial=Path(current.get('trial_dir',OUT))
            if (trial/'progress.json').is_file():progress=read(trial/'progress.json')
            value=progress.get('percent_model',0)
            escaped=html.escape(f"{current['status']} | {current.get('recipe',current.get('model',''))} | seed {current.get('seed','')} | {progress.get('task','')} epoch {progress.get('epoch','')}/{progress.get('epochs','')}")
            handle.update(HTML(f'<b>{escaped}</b><br><progress value="{value}" max="100" style="width:420px"></progress> {value:.2f}%<br>Dừng cell chỉ dừng hiển thị; tiến trình nền vẫn tiếp tục.'))
            if current['status'] in ('complete','research_failed_seven_models_completed','resume_needs_attention','benchmark_needs_attention'):break
            time.sleep(1)
    except KeyboardInterrupt:print('Background workflow continues; monitor stopped.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','start','preflight','evaluate']);parser.add_argument('--config')
    args=parser.parse_args()
    if args.action=='evaluate':evaluate(args.config)
    elif args.action=='start':print(json.dumps(start()))
    else:run(preflight_only=args.action=='preflight')
