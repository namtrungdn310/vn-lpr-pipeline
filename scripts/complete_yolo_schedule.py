"""Complete the original 150-epoch cosine/mosaic schedule before publishing.

Native early stopping may finish before the final low-LR/mosaic-off phase. Keep
one model/seed/optimizer chain, resume its latest optimizer-bearing checkpoint
when necessary, and stop at original epoch150. Never inspect test for this step.
Core frozen code and the original protocol remain intact; addenda record resumes.
"""
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.roboflow_paper.common import ROOT, config, folder, read, save, sha, memory


def alive(receipt, module):
    import psutil
    try:
        p = psutil.Process(receipt['pid'])
        return abs(p.create_time()-receipt['create_time']) < .1 and module in p.cmdline()
    except (psutil.NoSuchProcess, KeyError):
        return False


def plan():
    value = {'original_execution_sha256': sha(folder()/'execution_manifest.json'),
        'original_training_protocol_sha256': sha(folder()/'training/protocol.json'),
        'manager_code_sha256': sha(__file__), 'maximum_epoch': config()['additional_training']['epochs'],
        'rule': 'Finish the originally allocated150 epochs including the final cosine-LR and mosaic-off phase. If native early stopping ends earlier, resume latest valid optimizer-bearing state; do not initialize a new model or exceed epoch150 in the selected chain.',
        'original_patience': config()['additional_training']['patience'], 'continuation_patience': 150,
        'selection_split': 'val', 'test_used': False, 'new_architecture_or_seed_trials': 0,
        'bitwise_resume_guaranteed': False}
    path = folder()/'schedule_completion_plan.json'
    if path.exists() and read(path) != value:
        raise ValueError('Schedule completion plan changed')
    if not path.exists():save(path,value)
    return value


def resume():
    settings = folder()/'ultralytics_settings';settings.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(settings);os.environ['YOLO_AUTOINSTALL']='false'
    import torch
    import psutil
    from ultralytics import YOLO
    from scripts.roboflow_paper.train import ExactPolygonTrainer, callbacks
    from scripts.training_memory_preflight import configure_training_cpu
    configure_training_cpu();torch.set_num_threads(8)
    dest=folder()/'training'; completed=read(dest/'complete.json') if (dest/'complete.json').exists() else None
    epoch_count=len((dest/'results.csv').read_text(encoding='utf-8').splitlines())-1
    if completed and epoch_count>=config()['additional_training']['epochs']:
        return
    available=[]
    for path in [dest/'weights/last.pt',dest/'resumable_shadow.pt',dest/'weights/paper_best.pt']:
        if not path.exists():continue
        try:
            checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            if checkpoint.get('optimizer') is not None and checkpoint.get('epoch',-1)>=0:
                available.append((checkpoint['epoch']+1,path))
            del checkpoint
        except (RuntimeError,EOFError,OSError):pass
    if not available:raise ValueError('No intact optimizer-bearing checkpoint to complete schedule')
    epoch,path=max(available,key=lambda v:v[0]);snap=dest/'schedule_resume_start.pt'
    shutil.copy2(path,snap)
    archive=dest/'fragments'/f'before_resume_from_epoch_{epoch:03d}'
    archive.mkdir(parents=True,exist_ok=False)
    for name in ['results.csv','complete.json','paper_selection.json','last_epoch.json']:
        old=dest/name
        if old.exists():shutil.copy2(old,archive/name)
    for name in ['last.pt','best.pt','paper_best.pt']:
        old=dest/'weights'/name
        if old.exists():shutil.copy2(old,archive/name)
    if (dest/'complete.json').exists():(dest/'complete.json').unlink()
    # A final native save may be stripped before the shadow copies it. Preserve
    # that branch in fragments, then log only the optimizer chain being resumed.
    lines=(dest/'results.csv').read_text(encoding='utf-8').splitlines(keepends=True)
    kept=[lines[0]]+[line for line in lines[1:] if int(line.split(',')[0])<=epoch]
    (dest/'results.csv').write_text(''.join(kept),encoding='utf-8')
    save(archive/'resume_addendum.json',{'resume_epoch':epoch,'discarded_logged_epochs':epoch_count-epoch,
        'resume_checkpoint_sha256':sha(snap),'maximum_epoch':150,'patience_override':150,
        'optimizer_scaler_and_EMA_restored':True,'test_used':False,'plan_sha256':sha(folder()/'schedule_completion_plan.json')})
    while True:
        try:memory(12);break
        except RuntimeError:time.sleep(15)
    model=YOLO(str(snap),task='obb');callbacks(model)
    model.train(trainer=ExactPolygonTrainer,resume=True,patience=150,workers=config()['additional_training']['workers'],device=0)
    selected=read(dest/'paper_selection.json')
    if sha(selected['checkpoint'])!=selected['checkpoint_sha256']:raise ValueError('Resumed selection changed')
    save(dest/'complete.json',{'status':'complete','selected':selected,'protocol_sha256':sha(dest/'protocol.json'),
        'schedule_completion_plan_sha256':sha(folder()/'schedule_completion_plan.json'),'test_used':False,
        'same_optimizer_chain':True,'resume_epoch':epoch,'maximum_epoch':150})


def run():
    import psutil
    from ocr.paddle_suite_state import model_lock
    with model_lock(folder()/'schedule_manager'):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            plan()
            if not (folder()/'training/complete.json').exists():
                state=read(folder()/'state.json')
                try:
                    p=psutil.Process(state['pid'])
                    if 'scripts.roboflow_paper.train' in p.cmdline():
                        identity=p.create_time()
                        while True:
                            try:
                                if p.create_time()!=identity or not p.is_running():break
                            except psutil.NoSuchProcess:break
                            time.sleep(2)
                except (psutil.NoSuchProcess,KeyError):pass
            resume()
            lines=(folder()/'training/results.csv').read_text(encoding='utf-8').splitlines()
            if len(lines)-1!=150:raise ValueError('Full original epoch budget not completed')
            save(folder()/'schedule_completion.json',{'status':'complete','epochs_in_selected_chain':150,
                'plan_sha256':sha(folder()/'schedule_completion_plan.json'),'training_complete_sha256':sha(folder()/'training/complete.json'),
                'test_used':False,'extra_architecture_or_seed_search':False})
            from scripts.roboflow_paper.runner import start as core_start
            core_start()
        except BaseException as error:
            import traceback
            save(folder()/'schedule_failure.json',{'error':repr(error),'traceback':traceback.format_exc()})
            raise
        finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def start():
    import psutil
    path=folder()/'schedule_process.json'
    if (folder()/'schedule_completion.json').exists():
        from scripts.roboflow_paper.runner import start as core_start
        return core_start()
    if path.exists():
        p=read(path)
        if alive(p,'scripts.complete_yolo_schedule'):return p
    with (folder()/'schedule.log').open('ab') as stream:
        p=subprocess.Popen([str(ROOT/'.venv-train-torch/Scripts/python.exe'),'-X','utf8','-u','-B','-m','scripts.complete_yolo_schedule'],
            cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS,
            env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    value={'pid':p.pid,'create_time':psutil.Process(p.pid).create_time()};save(path,value);return value


def monitor():
    from scripts.roboflow_paper.runner import monitor as core_monitor
    return core_monitor()


if __name__=='__main__':
    run()
