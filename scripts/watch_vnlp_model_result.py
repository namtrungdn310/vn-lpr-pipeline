"""Read-only per-model progress and final validation report, independent of GPU jobs."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def tail(path,bytes_limit=50000):
    if not path.exists():return ''
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-bytes_limit))
        return stream.read().decode('utf-8',errors='replace')


def snapshot(name):
    from scripts.vnlp_budgeted_search import load_policy
    policy=load_policy();indices=policy['models'][name]['initial_indices']
    study=ROOT/'runs/ocr_vnlp/tuning'/policy['base_study_id']/name
    canonical=ROOT/'runs/ocr_vnlp'/name
    if (canonical/'selection.json').exists() and (study/'execution_budget_complete.json').exists():
        from ocr.adaptation.common import validate_frozen
        frozen=validate_frozen(name);completion=read(study/'execution_budget_complete.json')
        if frozen['details'].get('study_id')!=policy['base_study_id']:raise ValueError('Selected model belongs to another study')
        if completion['requested_trials']!=len(indices):raise ValueError('Completed model has another trial budget')
        details=frozen['details']
        return {'status':'complete','model':name,'selection_split':'val','test_used':False,
            'scores':details['val_scores'],'completed_configurations':len(indices),
            'quality_checks':details.get('quality_checks'),'selection_file':str(canonical/'selection.json'),
            'final_inference_runtime':read(canonical/'onnx/runtime.json'),
            'speed':'Pending the final CPU benchmark after all GPU training finishes.'}
    progress=[]
    for index in indices:
        trial=study/f'initial_{index}'
        results=sorted(trial.glob('attempt_*/result.json'))
        completed=next((read(p) for p in results if read(p).get('status')=='complete'),None)
        if completed:
            progress.append({'configuration':index,'status':'complete','native_pipeline_validation_scores':completed['scores']})
            continue
        attempts=sorted(trial.glob('attempt_*'))
        active={'configuration':index,'status':'not_started'}
        for attempt in reversed(attempts):
            folder=attempt/name
            for task in ('rec','det'):
                console=folder/task/'train_console.log';text=tail(console)
                matches=list(re.finditer(r'epoch:\s*\[(\d+)/(\d+)\]',text))
                if not matches:continue
                complete=(folder/task/'completed.json').exists()
                active={'configuration':index,'status':'native_task_complete' if complete else 'training',
                    'task':task.upper(),'epoch':int(matches[-1][1]),'epoch_budget':int(matches[-1][2]),
                    'log_updated':console.stat().st_mtime}
                break
            if active['status']!='not_started':break
        progress.append(active)
    return {'status':'running','model':name,'selection_split':'val','test_used':False,
        'configuration_budget':len(indices),'configurations':progress,
        'note':'Native trial scores precede whole-pipeline component selection and inference review; they are not the final model result.'}


def render(result):
    lines=[result['model'],'Status: '+result['status'],'Selection data: validation only; test not used.','']
    if result['status']=='complete':
        s=result['scores'];lines += [f"ACC (%): {s['ACC']:.4f}",f"CER (%): {s['CER']:.4f}",
            f"Correct plates: {s['correct']}/{s['samples']}",f"Character errors: {s['character_errors']}/{s['reference_characters']}",
            f"Completed configurations: {result['completed_configurations']}",f"Runtime: {result['final_inference_runtime']['family']}",
            'Speed: '+result['speed'],'Selection: '+result['selection_file']]
    else:
        for c in result.get('configurations',[]):
            line=f"Configuration {c['configuration']}/{result['configuration_budget']}: {c['status']}"
            if 'epoch' in c:line+=f" - {c['task']} epoch {c['epoch']}/{c['epoch_budget']}"
            lines.append(line)
        lines+=['',result.get('note','')]
    return '\n'.join(lines)+'\n'


def watch(name,interval=30):
    from ocr.config import save_json
    from ocr.paddle_suite_state import model_lock
    output=ROOT/'runs/ocr_vnlp/audits/model_results'/name;output.mkdir(parents=True,exist_ok=True)
    with model_lock(output/'watcher'):
        save_json(output/'process.json',{'pid':os.getpid(),'started':time.time(),'read_only':True})
        while True:
            result=snapshot(name);result['updated']=time.time()
            save_json(output/'status.json',result)
            temporary=output/'result.pending.txt';temporary.write_text(render(result),encoding='utf-8');temporary.replace(output/'result.txt')
            if result['status']=='complete':
                print('FINAL_VALIDATION_RESULT',name,json.dumps(result['scores']),flush=True);return
            time.sleep(interval)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);args=parser.parse_args()
    watch(args.model)
