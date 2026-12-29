"""Notebook entry: resume the appropriate saved stage without duplicate jobs."""
import os
import subprocess

from scripts.roboflow_paper.common import ROOT, folder, read, save, validate
from scripts.roboflow_paper.runner import monitor


def start():
    import psutil
    from ocr.paddle_suite_state import model_lock
    p = folder()
    if (p/'handoff.json').exists():
        validate(); return read(p/'handoff.json')
    if not (p/'schedule_completion.json').exists() or not (p/'minmax_compatibility_addendum.json').exists():
        from scripts.complete_yolo_schedule import start as scheduled_start
        return scheduled_start()
    with model_lock(p/'compatibility_launch'):
        receipt=p/'compatibility_controller.json'
        if receipt.exists():
            old=read(receipt)
            try:
                process=psutil.Process(old['pid'])
                if abs(process.create_time()-old['create_time'])<.1 and 'scripts.complete_yolo_quantization' in process.cmdline():
                    return old
            except psutil.NoSuchProcess:
                pass
        with (p/'controller.log').open('ab') as stream:
            process=subprocess.Popen([str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-X','utf8','-u','-B','-m',
                'scripts.complete_yolo_quantization'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS,
                env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        value={'pid':process.pid,'create_time':psutil.Process(process.pid).create_time()}
        save(receipt,value);return value
