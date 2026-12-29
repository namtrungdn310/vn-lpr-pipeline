"""Finish capacity checks and remeasure matched precisions only when graphs change.

Reuse the immutable evaluator as a library with an explicit output-folder binding;
never modify its source or original results. Record both parent and extra sources.
"""
import argparse
import csv
import ctypes
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import time
import zipfile

from scripts.yolo_capacity_common import ROOT,folder as research,baseline,read,save,sha,state,validate as validate_research


def folder():
    p=research()/'final_comparison';p.mkdir(exist_ok=True);return p


def validate():
    validate_research();m=read(folder()/'execution_manifest.json')
    for name,h in m['sources'].items():
        if sha(ROOT/name)!=h:raise ValueError('Final capacity source changed: '+name)
    if sha(research()/'selection.json')!=m['capacity_selection_sha256']:raise ValueError('Capacity selection changed')
    if sha(folder()/'dataset.json')!=m['dataset_sha256']:raise ValueError('Dataset changed')
    if sha(m['checkpoint'])!=m['checkpoint_sha256']:raise ValueError('Selected native checkpoint changed')
    if sha(folder()/'models/fp32/model.onnx')!=m['FP32_source_sha256']:raise ValueError('FP32 source changed')
    if (folder()/'selected_models.json').exists():
        for spec in read(folder()/'selected_models.json').values():
            if sha(spec['path'])!=spec['sha256']:raise ValueError('Selected deployed graph changed')
    return m


def bind():
    from scripts.roboflow_paper import evaluate,quantization
    evaluate.folder=folder;evaluate.state=state;quantization.folder=folder;quantization.state=state
    return evaluate,quantization


def child(environment,action,*args):
    from scripts.roboflow_paper.common import memory
    log=research()/'finalization.log'
    for attempt in range(12):
        while True:
            try:memory(6);break
            except RuntimeError as error:state('waiting_memory',error=str(error));time.sleep(10)
        offset=log.stat().st_size if log.exists() else 0
        with log.open('ab') as stream:
            command=[str(ROOT/environment/'Scripts/python.exe'),'-X','utf8','-u','-B','-m','scripts.yolo_capacity_final',action,*map(str,args)]
            p=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            code=p.wait()
        if code==0:return
        with log.open('rb') as stream:stream.seek(offset);text=stream.read().decode('utf-8',errors='replace')
        if 'MEMORY_GUARD' not in text or attempt==11:raise RuntimeError(f'Capacity child {action} failed; see {log}: '+text[-1800:])
        time.sleep(10)


def setup():
    from scripts.roboflow_paper.common import sources,config
    from ocr.adaptation.benchmark import environment
    from importlib.metadata import version
    selection=read(research()/'selection.json');chosen=selection['selected'] if selection['promote'] else None
    source=Path(chosen['path']) if chosen else baseline()/'models/fp32/model.onnx'
    proof=read(research()/'exports'/chosen['name']/'export_parity.json') if chosen else read(baseline()/'FP32_selection.json')['selected']['proof']
    reuse=sha(source)==sha(baseline()/'models/fp32/model.onnx')
    own_sources=sources()
    for name in ['scripts/yolo_capacity_common.py','scripts/yolo_capacity_research.py','scripts/yolo_capacity_train.py',
        'scripts/yolo_capacity_final.py','scripts/yolo_capacity_quantization.py','scripts/audit_yolo_capacity_uncertainty.py',
        'scripts/roboflow_ort_minmax_fix.py','scripts/verify_yolo_polygon_reference.py','scripts/audit_yolo_precision_ops.py',
        'configs/detection/yolo_capacity_research.json','tests/detection/test_yolo_capacity_quantization.py',
        'tests/detection/test_yolo_capacity_uncertainty.py']:
        own_sources[name]=sha(ROOT/name)
    m={'sources':own_sources,'capacity_selection_sha256':sha(research()/'selection.json'),
        'dataset_sha256':sha(baseline()/'dataset.json'),'parent_execution_sha256':sha(baseline()/'execution_manifest.json'),
        'evaluator_policy':config(),'FP32_source_sha256':sha(source),'checkpoint':proof['checkpoint'],
        'checkpoint_sha256':proof['checkpoint_sha256'],'fine_tune_promoted':chosen is not None,
        'test_used_for_selection':False,'same_previously_evaluated_test_not_fresh':True,
        'scope':'Same640 deployed architecture and exact evaluator; val-selected finite follow-up. No global optimum claim.',
        'environment':environment(),'packages':{name:version(name) for name in ['onnx','onnxruntime','numpy','scipy','psutil']}}
    m['unchanged_candidate_validation_cache_reused']=reuse
    m['parent_quantization_selection_sha256']=sha(baseline()/'quantization_selection.json')
    path=folder()/'execution_manifest.json'
    if path.exists() and read(path)!=m:raise ValueError('Final research manifest changed')
    save(path,m)
    for name in ['dataset.json','source_receipt.json','dataset_audit_summary.json','original_work_preservation.json']:
        target=folder()/name
        if not target.exists():shutil.copy2(baseline()/name,target)
    target=folder()/'models/fp32/model.onnx';target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and sha(target)!=sha(source):raise ValueError('Selected FP32 changed')
    if not target.exists():shutil.copy2(source,target)
    if reuse:
        cached=[('calibration.json','calibration.json'),('models/fp32/val.json','models/fp32/val.json')]
        for spec in config()['int8_candidates']+config()['int4_candidates']:
            for name in ['prepared.json','model.onnx','val.json','speed.json']:
                relative='candidates/'+spec['name']+'/'+name;cached.append((relative,relative))
        for source_name,target_name in cached:
            old=baseline()/source_name;target=folder()/target_name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and sha(target)!=sha(old):raise ValueError('Existing cached candidate differs')
            if not target.exists():shutil.copy2(old,target)
    save(folder()/'FP32_source.json',{'proof':proof,'research_candidate':chosen,'source_graph':str(source)})
    for name in own_sources:
        target=folder()/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(ROOT/name,target)
    return m


def ap(kind,split='val'):
    validate();evaluate,_=bind()
    path=folder()/'models'/kind/'model.onnx'
    output=path.parent/'val.json' if split=='val' else folder()/'test'/(kind+'.json')
    evaluate.assess(path,split,output)


def prepare(name):
    validate();_,quantization=bind()
    from scripts.roboflow_ort_minmax_fix import install,completed_sample_counts
    install();original=quantization.int8
    def checked(*args,**kwargs):
        completed_sample_counts.clear();value=original(*args,**kwargs)
        if completed_sample_counts!=[256]:raise ValueError('Not all256 train samples reduced')
        value['actual_calibration_samples_reduced']=256;value['compatibility_fix_sha256']=sha(ROOT/'scripts/roboflow_ort_minmax_fix.py')
        return value
    quantization.int8=checked;quantization.prepare(name)


def protected(name):
    validate();bind()
    from scripts import yolo_capacity_quantization as q
    q.folder=folder;q.baseline=folder
    q.prepare(name)


def choose():
    validate();from_base=read(folder()/'models/fp32/val.json')
    from scripts.roboflow_paper.quantization import qualified
    candidates=[]
    for path in [*(folder()/'candidates').glob('*/val.json'),*(folder()/'quantization').glob('*/val.json')]:
        val=read(path);proof=read(path.parent/'prepared.json');graph=path.parent/'model.onnx';speed=read(path.parent/'speed.json')
        expected=proof.get('graph_sha256') or proof['graph']['sha256']
        if sha(graph)!=expected or val['protocol']['model_sha256']!=expected:raise ValueError('Candidate graph/val mismatch')
        candidates.append({'name':path.parent.name,'precision':'int8' if path.parent.name.startswith('int8') else 'int4',
            'path':str(graph),'sha256':expected,'scope':proof['scope'],'quality_gate':qualified(val,from_base),
            'validation_AP50_95':val['AP']['AP50_95'],'validation_recall':val['operating']['Recall'],
            'val_mean_ms':speed['mean_ms'],'val_receipt':str(path),'bytes':graph.stat().st_size})
    graph=folder()/'models/fp32/model.onnx'
    selected={'fp32':{'path':str(graph),'sha256':sha(graph),'scope':'Original architecture YOLO26n-OBB FP32, fixed640 input',
        'quality_gate':True,'val_receipt':str(graph.parent/'val.json'),'validation_AP50_95':from_base['AP']['AP50_95'],
        'validation_recall':from_base['operating']['Recall']}}
    for precision in ['int8','int4']:
        group=[c for c in candidates if c['precision']==precision];eligible=[c for c in group if c['quality_gate']]
        best=min(eligible,key=lambda c:(c['val_mean_ms'],-c['validation_AP50_95'],c['bytes'])) if eligible else max(group,key=lambda c:(c['validation_AP50_95'],c['validation_recall'],-c['val_mean_ms']))
        target=folder()/'models'/precision/'model.onnx';target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha(target)!=best['sha256']:raise ValueError('Precision selection changed after freeze')
        if not target.exists():shutil.copy2(best['path'],target)
        selected[precision]={**best,'path':str(target)}
    value={'selection_split':'val','test_used_for_selection':False,'trials':candidates,'selected':selected}
    path=folder()/'quantization_selection.json'
    if path.exists() and read(path)!=value:raise ValueError('Quantization selection changed')
    save(path,value);save(folder()/'selected_models.json',selected);return selected


def timing(kind,index):
    validate();evaluate,_=bind();evaluate.timing(kind,int(index))


def reference():
    validate();from scripts.verify_yolo_polygon_reference import run
    selected=read(folder()/'selected_models.json')
    paths=[Path(spec['val_receipt']) for spec in selected.values()]+[folder()/'test'/(k+'.json') for k in selected]
    value=run(paths,folder()/'reference_evaluation/final_check.json')
    if value['status']!='passed':raise ValueError('Official reference AP check failed')


def precision():
    validate();from scripts import audit_yolo_precision_ops as module
    module.folder=folder;module.validate=validate;module.run()


def publish():
    from scripts.roboflow_paper import report
    report.folder=folder;report.publish()
    results=read(folder()/'results.json')
    fields=['Rank','Model','AP50','AP50_95','Precision','Recall','Speed','Speed_std','FPS','Speedup','Size_MB','quality_gate','scope']
    with (folder()/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(results)


def bundle():
    validate();p=folder();output=p/'paper_bundle';output.mkdir(exist_ok=True)
    def copy(source,target):
        source=Path(source);target=output/target;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha(target)!=sha(source):raise ValueError('Existing bundle evidence changed: '+str(target))
        if not target.exists():shutil.copy2(source,target)
    for kind,spec in read(p/'selected_models.json').items():copy(spec['path'],'models/yolo26n_obb_'+kind+'.onnx')
    manifest=read(p/'execution_manifest.json');copy(manifest['checkpoint'],'models/selected_checkpoint.pt')
    for name in ['comparison.md','comparison.csv','results.json','verification.json','execution_manifest.json',
        'selected_models.json','quantization_selection.json','FP32_source.json','source_receipt.json','dataset.json',
        'dataset_audit_summary.json','original_work_preservation.json','calibration.json','latency_intervals.json',
        'reference_evaluation/final_check.json','precision_diagnostics/precision_ops.json','quantization/plan.json']:
        copy(p/name,'evidence/'+name)
    for name in ['plan.json','selection.json','comparison.md','validation_error_analysis.json','annotation_orientation_diagnostic.json',
        'supplementary_resolution_plan.json','validation_uncertainty.json']:
        copy(research()/name,'capacity_research/'+name)
    copy(research()/'train.log','capacity_research/train.log')
    for path in (research()/'diagnostics').glob('*.json'):copy(path,'capacity_research/validation_alignment/'+path.name)
    for path in (research()/'trials').glob('*/*.json'):copy(path,'capacity_research/trials/'+path.relative_to(research()/'trials').as_posix())
    for path in (research()/'trials').glob('*/results.csv'):copy(path,'capacity_research/trials/'+path.relative_to(research()/'trials').as_posix())
    for path in (research()/'exports').glob('*/val.json'):copy(path,'capacity_research/val_receipts/'+path.parent.name+'.json')
    for path in (p/'source_snapshot').rglob('*'):
        if path.is_file():copy(path,'source_snapshot/'+path.relative_to(p/'source_snapshot').as_posix())
    for path in (p/'test').glob('*.json'):
        if '.partial.' not in path.name:copy(path,'test_receipts/'+path.name)
    for path in (p/'passes').glob('*/round_[0-9].json'):copy(path,'timing_receipts/'+path.relative_to(p/'passes').as_posix())
    for path in [*(p/'candidates').glob('*/*.json'),*(p/'quantization').glob('*/*.json')]:
        if '.partial.' not in path.name:copy(path,'candidate_receipts/'+path.parent.name+'/'+path.name)
    for path in (baseline()/'sources/reference_evaluator').glob('*.whl'):copy(path,'reference_evaluator/'+path.name)
    notes='''YOLO26n-OBB validation capacity follow-up (fixed640 deployment)

Original dataset, labels and splits remain unchanged: Roboflow v1,3591 train,
515 val,258 test. Source, normalization and exclusion evidence are included.
Baseline was trained150 epochs from DOTA; two additional20-epoch fine-tunes
probe low-LR mild-augmentation training at640/768. Model architecture is unchanged.
Native follow-up validation is square FP32; deployed candidates are selected using
full-val ONNX FP32 at640. The separate768 controls do not silently change this table.
The original published table is preserved in its original study folder.

This follow-up also probes two INT4 neck scopes protecting the backbone/head.
All quantized candidates share one FP32 checkpoint. INT8 calibration uses256
train images; the disclosed ORT1.20.1 MinMax buffer fix merges every buffer.
INT4 is genuine packed W4A32 mixed precision. Quality gate is no more than1pp
AP50-95 AND fixed-threshold recall loss on val. Lowest val latency breaks choices
among qualified scopes. No test scores select checkpoints, thresholds or scopes.

The same previously evaluated258-image test is used; it is not a fresh holdout.
AP uses exact polygon IoU,101-point mean,conf>=.001,maxDet300. Fixed P/R uses
conf.25,IoU.5,maxDet20. Official Ultralytics8.4.231 reference AP checks must pass.
CPU is i5-14600K,physical P cores logical0/2/4/6,ORT1.20.1 intra4/inter1,
OpenCV1,spinning off,batch1,warmup20,five independent processes per precision.
Latency includes letterbox+ONNX+decode, excludes file I/O/startup/OCR. SD is the
sample SD of five round means; FPS=1000/mean; slowest variant is speedup1.
If all selected graph hashes equal the control, complete verified control passes
are reused without rerunning unchanged graphs; this is declared in verification.

Validation bootstrap is descriptive after selection, not independent evidence of
superiority. This finite study cannot prove a global model optimum or independent
vehicle identities. Human annotation review is incomplete; labels were not edited.
'''
    (output/'README.txt').write_text(notes,encoding='utf-8')
    text='\\begin{tabular}{lrrrrrrrr}\n\\hline\nPrecision & AP50 & AP50:95 & P & R & ms/image $\\pm$ SD & FPS & Speedup & MB \\\\\n\\hline\n'
    for r in read(p/'results.json'):
        text+=f"{r['kind']} & {r['AP50']:.4f} & {r['AP50_95']:.4f} & {r['Precision']:.4f} & {r['Recall']:.4f} & {r['Speed']:.3f} $\\pm$ {r['Speed_std']:.3f} & {r['FPS']:.2f} & {r['Speedup']:.2f} & {r['Size_MB']:.3f} \\\\\n"
    (output/'comparison.tex').write_text(text+'\\hline\n\\end{tabular}\n',encoding='utf-8')
    files={path.relative_to(output).as_posix():sha(path) for path in output.rglob('*') if path.is_file() and path.name!='bundle_manifest.json'}
    save(output/'bundle_manifest.json',{'files_sha256':files,'builder_sha256':sha(__file__)})
    archive=p/'yolo26n_obb_capacity_checked_bundle.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file():z.write(path,'yolo26n_obb_capacity_checked/'+path.relative_to(output).as_posix())
    save(p/'paper_bundle.json',{'status':'complete','zip':str(archive),'zip_sha256':sha(archive),'files':len(files),'zip_bytes':archive.stat().st_size})


def run():
    import psutil,traceback
    from ocr.paddle_suite_state import model_lock
    with model_lock(research()/'final_controller'):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            if (folder()/'paper_bundle.json').exists():validate();return
            from scripts.yolo_capacity_research import child as research_child,select
            while not (research()/'selection.json').exists():
                if (research()/'failure.json').exists():raise RuntimeError('Capacity train failed')
                time.sleep(5)
            # Native research has completed all GPU work before any timing starts.
            for checkpoint in ['paper_best','last']:
                name='refine768_'+checkpoint+'_input768'
                research_child('.venv-train-torch','export',research()/'trials/refine768/weights'/(checkpoint+'.pt'),name,'768')
                research_child('.venv-benchmark','evaluate',name)
            select()
            from scripts.audit_yolo_capacity_uncertainty import run as uncertainty
            uncertainty();setup();child('.venv-benchmark','ap','fp32','val')
            from scripts.roboflow_paper.common import config
            for spec in config()['int8_candidates']+config()['int4_candidates']:child('.venv-benchmark','prepare',spec['name'])
            from scripts.yolo_capacity_quantization import SPECS
            for spec in SPECS:child('.venv-benchmark','protected',spec['name'])
            selected=choose();old=read(baseline()/'selected_models.json')
            unchanged=all(selected[k]['sha256']==old[k]['sha256'] for k in selected)
            if unchanged:
                shutil.copytree(baseline()/'test',folder()/'test',dirs_exist_ok=True)
                shutil.copytree(baseline()/'passes',folder()/'passes',dirs_exist_ok=True)
                # Timed selection SHA changes although model/data/protocol remain
                # identical. Retain original receipts intact; collect with their
                # original selection file in a separate declared reuse context.
                evaluate,_=bind();current=read(folder()/'selected_models.json')
                save(folder()/'selected_models_followup.json',current)
                save(folder()/'selected_models.json',old)
                evaluate.collect();save(folder()/'selected_models.json',current)
            else:
                for kind in selected:child('.venv-benchmark','ap',kind,'test')
                state('CPU_cooldown');time.sleep(15)
                for index in range(5):
                    order=list(selected);random.Random(42+index).shuffle(order)
                    for kind in order:
                        if not (folder()/'passes'/kind/f'round_{index+1}.json').exists():child('.venv-benchmark','timing',kind,str(index))
                evaluate,_=bind();evaluate.collect()
            from scripts.detection_paper.metrics import average_precision,operating
            for kind in selected:
                receipt=read(folder()/'test'/(kind+'.json'))
                if receipt['AP']!=average_precision(receipt['records']) or receipt['operating']!=operating(receipt['records'],.25,20,.5):
                    raise ValueError('Final test arithmetic differs from saved raw predictions')
            if len(list((folder()/'passes').glob('*/round_[0-9].json')))!=15:raise ValueError('Missing CPU passes')
            publish()
            results=read(folder()/'results.json');intervals={r['kind']:[r['Speed']-2.776445105*r['Speed_std']/math.sqrt(5),r['Speed']+2.776445105*r['Speed_std']/math.sqrt(5)] for r in results}
            save(folder()/'latency_intervals.json',{'95pct_t_intervals_of_round_means_ms':intervals})
            value={'status':'complete','test_images':258,'timing_passes':15,'all_quantization_validation_gates_passed':all(r['quality_gate'] for r in results),
                'FP32_fine_tune_promoted':read(folder()/'execution_manifest.json')['fine_tune_promoted'],'unchanged_control_timing_reused':unchanged,
                'parent_control_selection_sha256':sha(baseline()/'selected_models.json') if unchanged else None,
                'same_previously_evaluated_test_not_fresh':True,'test_used_for_selection':False,'dataset_unchanged':True,
                'architecture_unchanged':True,'global_optimum_claimed':False,'execution_sha256':sha(folder()/'execution_manifest.json')}
            save(folder()/'handoff.json',value);save(folder()/'verification.json',value)
            child('.venv-train-torch','reference');child('.venv-benchmark','precision');bundle()
            state('complete',1,1,status='complete')
        except BaseException as error:
            save(research()/'final_failure.json',{'error':repr(error),'traceback':traceback.format_exc()});state('needs_attention',status='needs_attention',error=repr(error));raise
        finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def start():
    import psutil
    from scripts.yolo_capacity_research import start as research_start
    research_start();path=research()/'final_process.json'
    if (folder()/'paper_bundle.json').exists():return read(folder()/'paper_bundle.json')
    if path.exists():
        value=read(path)
        try:
            p=psutil.Process(value['pid'])
            if abs(p.create_time()-value['create_time'])<.1 and 'scripts.yolo_capacity_final' in p.cmdline():return value
        except psutil.NoSuchProcess:pass
    with (research()/'final_controller.log').open('ab') as log:
        p=subprocess.Popen([str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-X','utf8','-u','-B','-m','scripts.yolo_capacity_final','run'],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS)
    value={'pid':p.pid,'create_time':psutil.Process(p.pid).create_time()};save(path,value);return value


def monitor():
    from IPython.display import display,HTML,Markdown
    import html
    view=display(HTML('Đang đọc nghiên cứu và bảng cuối…'),display_id=True)
    try:
        while True:
            s=read(research()/'state.json') if (research()/'state.json').exists() else {}
            text=f"{s.get('model','')} · {s.get('phase','')} · {s.get('progress_percent',0):.2f}%"
            if s.get('epoch'):text+=f" · epoch {s['epoch']}/{s['epochs']}"
            view.update(HTML('<b>'+html.escape(text)+'</b>'))
            if (folder()/'paper_bundle.json').exists() or s.get('status')=='needs_attention':break
            time.sleep(3)
    except KeyboardInterrupt:print('Đã dừng màn hình; các tiến trình nền tiếp tục.')
    if (folder()/'comparison.md').exists():display(Markdown((folder()/'comparison.md').read_text(encoding='utf-8')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action');parser.add_argument('args',nargs='*');a=parser.parse_args()
    if a.action=='run':run()
    elif a.action=='start':print(start())
    elif a.action=='ap':ap(*a.args)
    elif a.action=='prepare':prepare(*a.args)
    elif a.action=='protected':protected(*a.args)
    elif a.action=='timing':timing(*a.args)
    elif a.action=='reference':reference()
    elif a.action=='precision':precision()
