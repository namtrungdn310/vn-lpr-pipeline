"""Own one complete detector paper study, including GPU, export and quantization."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import random
import subprocess
import time

from .common import ROOT, config, folder, read, save, sha, state, memory, freeze, validate


def child(environment, module, *args, train=False):
    cfg = config(); required = 12 if train else 6
    log = folder() / ('training.log' if train else 'evaluation.log')
    command = [str(ROOT / environment / 'Scripts/python.exe'), '-X', 'utf8', '-u', '-B', '-m', module, *map(str, args)]
    for attempt in range(12):
        while True:
            try:
                memory(required); break
            except RuntimeError as error:
                state('waiting_memory', status='waiting_memory', error=str(error)); time.sleep(15)
        start = log.stat().st_size if log.exists() else 0
        with log.open('ab') as stream:
            p = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'YOLO_AUTOINSTALL': 'false'})
            code = p.wait()
        if code == 0:
            return
        with log.open('rb') as stream:
            stream.seek(start); output = stream.read().decode('utf-8', errors='replace')
        if 'MEMORY_GUARD' not in output or attempt == 11:
            raise RuntimeError('Study child failed; see ' + str(log) + '\n' + output[-2500:])
        state('memory_recovery', status='waiting_memory', attempt=attempt+1); time.sleep(15)


def ensure_training():
    import psutil
    dest = folder(); complete = dest / 'training/complete.json'
    if complete.exists():
        return
    # Adopt the already authorized foreground launch without starting a second GPU job.
    p = read(dest / 'state.json') if (dest / 'state.json').exists() else {}
    try:
        process = psutil.Process(p['pid'])
        if 'scripts.roboflow_paper.train' in process.cmdline():
            identity = process.create_time()
            save(dest / 'training/adopted_process.json', {'pid': process.pid, 'create_time': identity})
            while True:
                try:
                    if process.create_time() != identity or not process.is_running(): break
                except psutil.NoSuchProcess:
                    break
                time.sleep(5)
    except (KeyError, psutil.NoSuchProcess):
        pass
    if not complete.exists():
        child('.venv-train-torch', 'scripts.roboflow_paper.train', train=True)


def run():
    from ocr.paddle_suite_state import model_lock
    from . import quantization, report
    from .evaluate import collect
    dest = folder()
    with model_lock(dest / 'controller'):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            if (dest / 'handoff.json').exists():
                validate(); return read(dest / 'handoff.json')
            freeze(); ensure_training()
            child('.venv-train-torch', 'scripts.roboflow_paper.export')
            for spec in config()['int8_candidates'] + config()['int4_candidates']:
                child('.venv-benchmark', 'scripts.roboflow_paper.quantization', spec['name'])
            quantization.select()
            selected = read(dest / 'selected_models.json')
            # All decisions and quality gates are locked before any new test pass.
            for kind, spec in selected.items():
                child('.venv-benchmark', 'scripts.roboflow_paper.evaluate', 'ap', '--model', spec['path'], '--split', 'test', '--output', dest / 'test' / (kind + '.json'))
            state('CPU_cooldown_after_GPU_work')
            time.sleep(15)
            for index in range(config()['rounds']):
                order = list(selected); random.Random(config()['seed'] + index).shuffle(order)
                for kind in order:
                    if not (dest / 'passes' / kind / f'round_{index+1}.json').exists():
                        child('.venv-benchmark', 'scripts.roboflow_paper.evaluate', 'timing', '--kind', kind, '--round', index)
                    collect(); report.publish()
            value = report.finalize(); state('complete', 1, 1, status='complete'); return value
        except BaseException as error:
            import traceback
            save(dest / 'failure.json', {'error': repr(error), 'traceback': traceback.format_exc(), 'updated': time.time()})
            state('needs_attention', status='needs_attention', error=repr(error)); raise
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def start():
    import psutil
    from ocr.paddle_suite_state import model_lock
    dest = folder()
    with model_lock(dest / 'launch'):
        if (dest / 'handoff.json').exists():
            return read(dest / 'handoff.json')
        path = dest / 'process.json'
        if path.exists():
            old = read(path)
            try:
                p = psutil.Process(old['pid'])
                if abs(p.create_time() - old['create_time']) < .1 and 'scripts.roboflow_paper.runner' in p.cmdline():
                    return old
            except psutil.NoSuchProcess:
                pass
        with (dest / 'controller.log').open('ab') as stream:
            p = subprocess.Popen([str(ROOT / '.venv-benchmark/Scripts/python.exe'), '-X', 'utf8', '-u', '-B', '-m',
                'scripts.roboflow_paper.runner', 'run'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        value = {'pid': p.pid, 'create_time': psutil.Process(p.pid).create_time(), 'folder': str(dest)}
        save(path, value); return value


def monitor():
    import html
    from IPython.display import HTML, Markdown, display
    from .report import table
    view = display(HTML('Đang đọc trạng thái YOLO26n-OBB…'), display_id=True)
    try:
        while True:
            p = read(folder() / 'state.json') if (folder() / 'state.json').exists() else {}
            percent = p.get('model_progress_percent', p.get('progress_percent', 0.))
            text = f"{p.get('model','')} · {p.get('phase','')} · {percent:.2f}%"
            if p.get('epoch'):
                text += f" · epoch {p['epoch']}/{p['epochs']}"
            view.update(HTML('<b>' + html.escape(text) + '</b>'))
            if p.get('status') in ['complete', 'needs_attention']:
                if p.get('error'): print(p['error'])
                break
            time.sleep(3)
    except KeyboardInterrupt:
        print('Đã dừng màn hình; tiến trình nền tiếp tục.')
    display(Markdown(table()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['start', 'run', 'status']); args = parser.parse_args()
    if args.action == 'start':
        print(json.dumps(start()))
    elif args.action == 'run':
        run()
    else:
        print(json.dumps(read(folder() / 'state.json'), ensure_ascii=False))
