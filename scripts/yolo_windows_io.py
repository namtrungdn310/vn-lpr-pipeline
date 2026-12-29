"""Retry brief Windows file-sharing conflicts without modifying frozen measurements.

The adapter only changes os.replace for this study's output directory. Children
inherit it through an explicit sitecustomize directory on PYTHONPATH. No model,
image transform, timer, CPU setting or existing receipt is rewritten.
"""
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(r'D:\training\vn-lpr-pipeline\runs\yolo_paper_20261208').resolve()
ORIGINAL_REPLACE = os.replace
ATTEMPTS = 80


def atomic_replace(source, destination, *args, **kwargs):
    try:
        inside = Path(destination).resolve().is_relative_to(BASE)
    except (TypeError, ValueError, OSError):
        inside = False
    if not inside:
        return ORIGINAL_REPLACE(source, destination, *args, **kwargs)
    for attempt in range(ATTEMPTS):
        try:
            return ORIGINAL_REPLACE(source, destination, *args, **kwargs)
        except PermissionError:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(.05)


atomic_replace._yolo_windows_retry = True


def install():
    if not getattr(os.replace, '_yolo_windows_retry', False):
        os.replace = atomic_replace


def configure():
    install()
    from scripts.detection_paper.common import save, sha, validate
    validate()
    bootstrap = BASE / 'maintenance/windows_io_bootstrap'
    bootstrap.mkdir(parents=True, exist_ok=True)
    hook = bootstrap / 'sitecustomize.py'
    source = 'from scripts.yolo_windows_io import install\ninstall()\n'
    if hook.exists() and hook.read_text(encoding='utf-8') != source:
        raise ValueError('Unexpected existing Python bootstrap')
    if not hook.exists():
        hook.write_text(source, encoding='utf-8')
    parts = [str(bootstrap), str(ROOT)] + os.environ.get('PYTHONPATH', '').split(os.pathsep)
    os.environ['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(p for p in parts if p))
    path = BASE / 'maintenance/windows_io_retry.json'
    receipt = {'adapter_sha256': sha(__file__), 'bootstrap_sha256': sha(hook),
        'execution_manifest_sha256': sha(BASE / 'execution_manifest.json'),
        'frozen_sources_unchanged': True, 'retry_attempts': ATTEMPTS, 'retry_delay_seconds': .05,
        'scope': 'Only os.replace in this study output directory; inference and timing code unchanged.',
        'does_not_start_jobs_on_import': True}
    if path.exists():
        from scripts.detection_paper.common import read
        if read(path) != receipt:
            raise ValueError('Windows I/O adapter provenance changed')
    else:
        save(path, receipt)
    return receipt


def start():
    """Called explicitly by notebook 13 after a reboot, never on module import."""
    configure()
    import psutil
    from scripts.detection_paper.runner import start as baseline_start
    from scripts.detection_paper.common import read
    result = baseline_start()
    if 'pid' in result:
        # A newly launched baseline must replace its old error state before the
        # queued follow-up reads it. This avoids a race when resuming after failure.
        for _ in range(100):
            path = BASE / 'state.json'
            state = read(path) if path.exists() else {}
            if state.get('status') != 'needs_attention':
                break
            try:
                process = psutil.Process(result['pid'])
                if abs(process.create_time() - result['create_time']) >= .1:
                    raise RuntimeError('Baseline process identity changed')
            except psutil.NoSuchProcess:
                raise RuntimeError('Baseline restart failed; see controller.log')
            time.sleep(.1)
        else:
            raise RuntimeError('Baseline did not clear its prior error state; see controller.log')
    from scripts.yolo_int4_research import start as followup_start
    return followup_start()


def monitor():
    from scripts.yolo_int4_research import monitor as followup_monitor
    return followup_monitor()
