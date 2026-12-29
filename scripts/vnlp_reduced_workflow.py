"""Resume the remaining seven-model workflow under the user's shorter budget."""
import argparse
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
from scripts.vietlpr_paper_workflow import OUT,TRAIN,CPU,read,save,digest,state,child,monitor
from scripts.vnlp_budgeted_search import POLICY,load_policy


def execution_root():return ROOT/'runs/ocr_vnlp/execution_budget'/digest(POLICY)[:16]


def resume_optional_research():
    policy=ROOT/'configs/ocr/pp6_inference_research.json'
    if policy.exists() and read(policy).get('enabled') and (ROOT/'runs/ocr_vnlp/PP-OCRv6_small/selection.json').exists():
        from scripts.pp6_inference_research import start as start_research
        return start_research()


def wait_for_existing_model(name):
    """Adopt an orphaned synchronous model search without launching a second trainer."""
    import psutil
    existing=[]
    for process in psutil.process_iter(['pid','cmdline']):
        command=process.info['cmdline'] or []
        if (process.pid!=os.getpid() and 'scripts.vnlp_budgeted_search' in command
                and '--model' in command and command[command.index('--model')+1]==name):
            existing.append(process)
    if existing:
        state(status='resuming_seven_models',model=name,adopted_model_pids=[p.pid for p in existing],
            note='Waiting for the existing native search; no duplicate GPU training')
        print('ADOPT_EXISTING_SEARCH',name,[p.pid for p in existing],flush=True)
        for process in existing:
            while process.is_running():
                try:process.wait(timeout=10)
                except psutil.TimeoutExpired:continue


def run():
    final_policy=ROOT/'configs/ocr/vnlp_final_review.json'
    if final_policy.exists() and read(final_policy).get('enabled'):
        from scripts.vnlp_tail_review import run_controller
        return run_controller()
    from ocr.paddle_suite_state import model_lock
    from ocr.adaptation.search import study
    from ocr.adaptation.common import validate_frozen
    from scripts.training_memory_preflight import check,configure_training_cpu
    policy=load_policy();check();configure_training_cpu()
    if study()[2]!=policy['base_study_id']:raise ValueError('Original study changed')
    if read(OUT/'research_complete.json')['status']!='complete':raise ValueError('VietLPR research not complete; refuse to replace its controller')
    folder=execution_root();folder.mkdir(parents=True,exist_ok=True)
    with model_lock(OUT/'controller'):
        try:
            manifest={'base_study_id':policy['base_study_id'],'budget_policy':policy,'budget_sha256':digest(POLICY),
                'code_sha256':{p:digest(ROOT/p) for p in ['scripts/vnlp_budgeted_search.py','scripts/vnlp_reduced_workflow.py','scripts/vnlp_runtime_module.py','scripts/paddle_export_compat.py','scripts/vnlp_budget_gate.py']},
                'original_research_plan_preserved':str(OUT/'frozen_plan.json')}
            if (folder/'manifest.json').exists() and read(folder/'manifest.json')!=manifest:raise ValueError('Reduced execution code changed; inspect before resume')
            save(folder/'manifest.json',manifest)
            resume_optional_research()
            for name in ['VietLPR_v1','CCT_S_VN']:
                frozen=validate_frozen(name)
                if frozen['details'].get('study_id')!=policy['base_study_id']:raise ValueError('Completed model identity changed')
            # An existing search owns the suite-wide automation lock, including while
            # CPU component selection runs. Adopt it before trying even a reuse call.
            for name in policy['models']:
                if not policy['models'][name].get('reuse_completed'):wait_for_existing_model(name)
            for name in ['PP-OCRv4_mobile','PP-OCRv6_small','PP-OCRv5_mobile','PP-OCRv6_tiny','LPRNet_VN']:
                state(status='resuming_seven_models',model=name,budget_policy=str(POLICY),
                    requested_trials=len(policy['models'][name]['initial_indices']))
                wait_for_existing_model(name)
                child([TRAIN,ROOT/'scripts/vnlp_runtime_module.py','scripts.vnlp_budgeted_search','--model',name],folder/'suite.log',guard=True)
            child([TRAIN,ROOT/'scripts/quiet_python_module.py','ocr.adaptation.search','--finalize'],folder/'suite.log')
            save(OUT/'seven_models_resumed_complete.json',{'status':'complete','study_id':policy['base_study_id'],
                'execution_budget_amendment':str(folder/'manifest.json'),'sha256':digest(POLICY)})
            state(status='final_paper_benchmark',budget_policy=str(POLICY))
            save(OUT/'paper_benchmark/execution_budget_amendment.json',manifest)
            child([CPU,ROOT/'scripts/vietlpr_paper_benchmark.py','run'],OUT/'paper_benchmark.log')
            note='\n\nTraining-budget amendment: PP-OCRv4_mobile and PP-OCRv5_mobile use one completed training trial each; PP-OCRv6_small, PP-OCRv6_tiny and LPRNet_VN use two each. CCT and VietLPR retain their previously completed searches. Unequal tuning budgets are disclosed; see execution_budget_amendment.json.\n'
            for filename in ['seven_models.md','research_comparison.md']:
                path=OUT/'paper_benchmark'/filename
                if path.exists() and 'Training-budget amendment:' not in path.read_text(encoding='utf-8'):
                    with path.open('a',encoding='utf-8') as stream:stream.write(note)
            state(status='complete',budget_policy=str(POLICY))
        except Exception as exc:
            save(folder/'failure.json',{'error':repr(exc),'traceback':traceback.format_exc(),'time':time.time()})
            state(status='resume_needs_attention',error=repr(exc),budget_policy=str(POLICY));raise


def start():
    final_policy=ROOT/'configs/ocr/vnlp_final_review.json'
    if final_policy.exists() and read(final_policy).get('enabled'):
        from scripts.vnlp_tail_review import start as start_tail_review
        return start_tail_review()
    import psutil
    from ocr.paddle_suite_state import model_lock
    folder=execution_root();folder.mkdir(parents=True,exist_ok=True)
    resume_optional_research()
    with model_lock(folder/'launch'):
        pointer=folder/'controller_process.json'
        if pointer.exists():
            old=read(pointer)
            try:
                proc=psutil.Process(old['pid'])
                if abs(proc.create_time()-old['create_time'])<.01 and 'vnlp_reduced_workflow.py' in ' '.join(proc.cmdline()):return old
            except psutil.NoSuchProcess:pass
        if (OUT/'state.json').exists() and read(OUT/'state.json')['status']=='complete':return {'status':'complete'}
        with (folder/'controller.log').open('a',encoding='utf-8') as log:
            proc=subprocess.Popen([str(TRAIN),str(Path(__file__)),'run'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS,
                env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONUNBUFFERED':'1'})
        result={'pid':proc.pid,'create_time':psutil.Process(proc.pid).create_time(),'log':str(folder/'controller.log')}
        save(pointer,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','start']);a=p.parse_args()
    if a.action=='run':run()
    else:print(json.dumps(start()))
