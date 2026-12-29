"""Bounded validation-only model-capacity study; preserve published controls."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from scripts.yolo_capacity_common import ROOT,POLICY,config,folder,baseline,read,save,sha,memory,state,validate


def freeze():
    dest=folder();base=baseline()
    chosen=read(base/'FP32_selection.json')['selected']['proof']
    names=['scripts/yolo_capacity_common.py','scripts/yolo_capacity_train.py','scripts/yolo_capacity_research.py',
        'configs/detection/yolo_capacity_research.json']
    value={'policy':config(),'sources':{n:sha(ROOT/n) for n in names},'baseline_execution_sha256':sha(base/'execution_manifest.json'),
        'initial_checkpoint':chosen['checkpoint'],'initial_checkpoint_sha256':chosen['checkpoint_sha256'],
        'dataset_sha256':sha(base/'dataset.json'),'original_training_epochs':150,'additional_maximum_epochs':40,
        'test_access_for_research_selection':False,'global_optimum_claimed':False}
    target=dest/'plan.json'
    if target.exists() and read(target)!=value:raise ValueError('Research plan changed')
    if not target.exists():
        save(target,value)
        for name in names:
            target=dest/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    return value


def child(env,action,*args):
    for attempt in range(4):
        while True:
            try:memory(10 if action=='train' else 6);break
            except RuntimeError as error:state('waiting_memory',error=str(error));time.sleep(10)
        log=folder()/(action+'.log');offset=log.stat().st_size if log.exists() else 0
        with log.open('ab') as stream:
            module='scripts.yolo_capacity_train' if action=='train' else 'scripts.yolo_capacity_research'
            command=[str(ROOT/env/'Scripts/python.exe'),'-X','utf8','-u','-B','-m',module]
            if action!='train':command.append(action)
            process=subprocess.Popen([*command,*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            code=process.wait()
        if code==0:return
        with log.open('rb') as stream:stream.seek(offset);error=stream.read().decode('utf-8',errors='replace')
        if 'MEMORY_GUARD' not in error or attempt==3:raise RuntimeError(error[-3500:])
        time.sleep(10)


def diagnose():
    import torch
    from scripts.yolo_capacity_train import SquareFP32Validator
    from scripts.roboflow_paper.train import ExactPolygonValidator
    from scripts.training_memory_preflight import configure_training_cpu
    configure_training_cpu();torch.set_num_threads(8)
    plan=validate();dest=folder()/'diagnostics';dest.mkdir(exist_ok=True)
    class ShapeValidator(ExactPolygonValidator):
        def preprocess(self,batch):
            self.shapes=getattr(self,'shapes',set());self.shapes.add(tuple(batch['img'].shape[-2:]));return super().preprocess(batch)
    for name,rect,half in [('native_rect_FP16',True,True),('square_FP32',False,False)]:
        path=dest/(name+'.json')
        if path.exists():continue
        state('validation_alignment_diagnostic',model=name)
        validator=ShapeValidator(args={'model':plan['initial_checkpoint'],'data':str(baseline()/'dataset/data.yaml'),
            'imgsz':640,'batch':32,'workers':2,'device':0,'half':half,'rect':rect,'conf':.001,'max_det':300,
            'plots':False,'save_json':False,'save_txt':False,'project':str(dest),'name':name,'exist_ok':True})
        validator(model=plan['initial_checkpoint'])
        save(path,{'scores':validator.exact_scores,'actual_input_shapes':[list(v) for v in sorted(validator.shapes)],
            'rect':rect,'half':half,'checkpoint_sha256':plan['initial_checkpoint_sha256'],'split':'val','test_used':False})


def export(checkpoint,name,size=640):
    import torch,onnx
    from ultralytics import YOLO
    from plate_detection.runtime import PlateDetector,letterbox
    from plate_detection.data import read_image
    from plate_detection.train import compare_outputs
    from scripts.roboflow_paper.common import cpu
    cpu();torch.set_num_threads(4);validate();checkpoint=Path(checkpoint)
    dest=folder()/'exports'/name;dest.mkdir(parents=True,exist_ok=True);receipt=dest/'export_parity.json'
    if receipt.exists():
        value=read(receipt)
        if value['checkpoint_sha256']!=sha(checkpoint) or value['graph_sha256']!=sha(dest/'model.onnx'):raise ValueError('Export changed')
        return
    copy=dest/'source.pt';shutil.copy2(checkpoint,copy)
    os.environ['YOLO_CONFIG_DIR']=str(folder()/'ultralytics_settings');os.environ['YOLO_AUTOINSTALL']='false'
    model=YOLO(str(copy),task='obb');state('export_FP32_candidate',model=name)
    graph=Path(model.export(format='onnx',imgsz=size,batch=1,dynamic=False,half=False,simplify=False,opset=17,nms=False,device='cpu'))
    shutil.copy2(graph,dest/'model.onnx');onnx.checker.check_model(str(dest/'model.onnx'))
    loaded=onnx.load(dest/'model.onnx')
    if any(t.data_type==onnx.TensorProto.FLOAT16 for t in loaded.graph.initializer):raise ValueError('Expected FP32')
    infer=PlateDetector(dest/'model.onnx',size=size,confidence=.25,max_det=20,threads=4);checks=[]
    model.model.float().cpu().eval()
    for row in [r for r in read(baseline()/'dataset.json')['rows'] if r['split']=='val'][:8]:
        x=letterbox(read_image(row['path']),size)[0]
        with torch.no_grad():native=model.model(torch.from_numpy(x))
        native=native[0] if isinstance(native,(list,tuple)) else native
        actual=infer.engine.run(None,{infer.input:x})[0];matched,error=compare_outputs(native.numpy(),actual,.25)
        checks.append({'id':row['id'],'matched':matched,'max_score_error':error})
    if not sum(c['matched'] for c in checks):raise ValueError('No object in parity samples')
    save(receipt,{'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'graph_sha256':sha(dest/'model.onnx'),
        'size':size,'checks':checks,'precision':'FP32','split':'val','test_used':False,'plan_sha256':sha(folder()/'plan.json')})


def evaluate(name):
    from plate_detection.runtime import PlateDetector
    from plate_detection.data import read_image
    from scripts.roboflow_paper.common import cpu
    from scripts.detection_paper.metrics import average_precision,operating
    cpu();validate();dest=folder()/'exports'/name;proof=read(dest/'export_parity.json');graph=dest/'model.onnx'
    if sha(graph)!=proof['graph_sha256']:raise ValueError('Graph changed')
    path=dest/'val.json'
    if path.exists():return
    rows=[r for r in read(baseline()/'dataset.json')['rows'] if r['split']=='val'];partial=dest/'val.partial.json'
    expected={'model_sha256':sha(graph),'dataset_sha256':sha(baseline()/'dataset.json'),'plan_sha256':sha(folder()/'plan.json'),'split':'val','size':proof['size']}
    ledger=read(partial) if partial.exists() else {'protocol':expected,'records':{}}
    if ledger['protocol']!=expected:raise ValueError('Partial changed')
    infer=PlateDetector(graph,size=proof['size'],confidence=.001,max_det=300,threads=4)
    for i,row in enumerate(rows,1):
        if row['id'] not in ledger['records']:
            if sha(row['path'])!=row['image_sha256'] or sha(row['label'])!=row['label_sha256']:raise ValueError('Val source changed')
            ledger['records'][row['id']]={'id':row['id'],'image_sha256':row['image_sha256'],'label_sha256':row['label_sha256'],
                'gt':row['GT'],'predictions':infer(read_image(row['path']))}
        if i%16==0 or i==len(rows):memory();save(partial,ledger);state('full_validation_FP32',i,len(rows),model=name)
    records=[ledger['records'][r['id']] for r in rows]
    save(path,{'protocol':expected,'AP':average_precision(records),'operating':operating(records,.25,20,.5),
        'images':len(rows),'GT_objects':sum(len(r['GT']) for r in rows),'records':records,'test_used_for_selection':False})


def select():
    base=read(baseline()/'models/fp32/val.json');cfg=config();rows=[]
    for p in (folder()/'exports').glob('*/val.json'):
        value=read(p);proof=read(p.parent/'export_parity.json')
        rows.append({'name':p.parent.name,'path':str(p.parent/'model.onnx'),'graph_sha256':proof['graph_sha256'],
            'checkpoint':proof['checkpoint'],'checkpoint_sha256':proof['checkpoint_sha256'],'size':proof['size'],
            'AP50':value['AP']['AP50'],'AP50_95':value['AP']['AP50_95'],'recall':value['operating']['Recall'],'TP':value['operating']['TP']})
    eligible=[r for r in rows if r['size']==640 and r['AP50_95']>=base['AP']['AP50_95']+cfg['promotion_min_AP50_95_gain_pp']
        and r['TP']>=base['operating']['TP']-cfg['promotion_max_recall_loss_objects']]
    selected=max(eligible,key=lambda r:(r['AP50_95'],r['recall'],r['AP50'])) if eligible else None
    result={'status':'complete','baseline_AP50_95':base['AP']['AP50_95'],'trials':rows,'promote':selected is not None,
        'selected':selected,'selection_split':'val','test_used_for_selection':False,'global_optimum_claimed':False}
    save(folder()/'selection.json',result)
    text='| Candidate | Input | AP50 (%) | AP50–95 (%) | Recall (%) |\n|---|---:|---:|---:|---:|\n'
    text+=f"| Published baseline | 640 | {base['AP']['AP50']:.4f} | {base['AP']['AP50_95']:.4f} | {base['operating']['Recall']:.4f} |\n"
    for r in sorted(rows,key=lambda r:(r['size'],-r['AP50_95'])):text+=f"| {r['name']} | {r['size']} | {r['AP50']:.4f} | {r['AP50_95']:.4f} | {r['recall']:.4f} |\n"
    (folder()/'comparison.md').write_text(text,encoding='utf-8');return result


def run():
    import ctypes,traceback
    from ocr.paddle_suite_state import model_lock
    with model_lock(folder()/'controller'):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            freeze();validate();child('.venv-train-torch','diagnose')
            for spec in config()['trials']:
                child('.venv-train-torch','train',spec['name'])
                d=folder()/'trials'/spec['name']/'weights'
                checkpoints=[d/'paper_best.pt',d/'last.pt',*sorted(d.glob('epoch*.pt'))]
                for ckpt in checkpoints:
                    name=spec['name']+'_'+ckpt.stem
                    child('.venv-train-torch','export',ckpt,name,'640');child('.venv-benchmark','evaluate',name)
            # Same original weights, different input size: isolate resolution-only headroom.
            child('.venv-train-torch','export',read(folder()/'plan.json')['initial_checkpoint'],'baseline768','768')
            child('.venv-benchmark','evaluate','baseline768')
            value=select();state('ready_for_paper_refresh' if value['promote'] else 'complete',1,1,status='complete')
            return value
        except BaseException as error:
            save(folder()/'failure.json',{'error':repr(error),'traceback':traceback.format_exc()});state('needs_attention',status='needs_attention',error=repr(error));raise
        finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def start():
    import psutil
    from ocr.paddle_suite_state import model_lock
    with model_lock(folder()/'launch'):
        if (folder()/'selection.json').exists():return read(folder()/'selection.json')
        p=folder()/'process.json'
        if p.exists():
            old=read(p)
            try:
                process=psutil.Process(old['pid'])
                if abs(process.create_time()-old['create_time'])<.1 and 'scripts.yolo_capacity_research' in process.cmdline():return old
            except psutil.NoSuchProcess:pass
        freeze()
        with (folder()/'controller.log').open('ab') as stream:
            process=subprocess.Popen([str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-X','utf8','-u','-B','-m','scripts.yolo_capacity_research','run'],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS)
        value={'pid':process.pid,'create_time':psutil.Process(process.pid).create_time()};save(p,value);return value


def monitor():
    from IPython.display import display,HTML,Markdown
    import html
    view=display(HTML('Đang đọc tiến độ nghiên cứu YOLO…'),display_id=True)
    try:
        while True:
            s=read(folder()/'state.json') if (folder()/'state.json').exists() else {}
            text=f"{s.get('model','')} · {s.get('phase','')} · {s.get('progress_percent',0):.2f}%"
            if s.get('epoch'):text+=f" · epoch {s['epoch']}/{s['epochs']}"
            view.update(HTML('<b>'+html.escape(text)+'</b>'))
            if s.get('status') in ['complete','needs_attention']:break
            time.sleep(3)
    except KeyboardInterrupt:print('Đã dừng màn hình; tiến trình nền tiếp tục.')
    if (folder()/'comparison.md').exists():display(Markdown((folder()/'comparison.md').read_text(encoding='utf-8')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','start','diagnose','export','evaluate']);parser.add_argument('args',nargs='*');a=parser.parse_args()
    if a.action=='run':run()
    elif a.action=='start':print(start())
    elif a.action=='diagnose':diagnose()
    elif a.action=='export':export(a.args[0],a.args[1],int(a.args[2]))
    elif a.action=='evaluate':evaluate(a.args[0])
