import hashlib
import json
import os
from pathlib import Path
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / 'configs/detection/roboflow_paper.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.pending')
    with pending.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    for attempt in range(80):
        try:
            pending.replace(path); return
        except PermissionError:
            if attempt == 79:
                raise
            time.sleep(.05)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def config():
    return read(POLICY)


def folder():
    dest = Path(config()['output']); dest.mkdir(parents=True, exist_ok=True); return dest


def state(phase, done=0, total=0, **extra):
    save(folder() / 'state.json', {'status': 'running', 'phase': phase, 'completed': done, 'total': total,
        'progress_percent': round(100 * done / total, 2) if total else 0., 'pid': os.getpid(), 'updated': time.time(), **extra})


def memory(required=4):
    from scripts.training_memory_preflight import memory_snapshot
    value = memory_snapshot()
    if value['available_gib'] < required or value['commit_used_gib'] / value['commit_limit_gib'] >= .85:
        raise RuntimeError('MEMORY_GUARD: ' + str(value))
    return value


def cpu():
    import cv2
    import psutil
    from ocr.cpu_protocol import apply
    context = apply(); cv2.setNumThreads(1); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    return context


def sources():
    paths = list(Path(__file__).parent.glob('*.py')) + [POLICY,
        ROOT / 'scripts/detection_paper/metrics.py', ROOT / 'scripts/yolo_int4_research.py',
        ROOT / 'scripts/detection_paper/common.py', ROOT / 'scripts/vietlpr_paper_benchmark.py',
        ROOT / 'plate_detection/runtime.py', ROOT / 'plate_detection/data.py', ROOT / 'plate_detection/quality.py',
        ROOT / 'plate_detection/train.py', ROOT / 'ocr/yolo_int8_refinement.py', ROOT / 'ocr/cpu_protocol.py',
        ROOT / 'configs/detection/split_review.json', ROOT / 'tests/detection/test_roboflow_paper.py']
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def freeze():
    import shutil
    from importlib.metadata import version
    from ocr.adaptation.benchmark import environment
    dest = folder(); cfg = config(); baseline = ROOT / 'runs/plate_detection/yolo26n_obb'
    if sha(baseline / 'weights/best.pt') != cfg['baseline_checkpoint_sha256'] or sha(baseline / 'onnx/model.onnx') != cfg['baseline_onnx_sha256']:
        raise ValueError('Original detector changed')
    value = {'policy': cfg, 'sources': sources(), 'dataset_sha256': sha(dest / 'dataset.json'),
        'source_receipt_sha256': sha(dest / 'source_receipt.json'), 'environment': environment(),
        'packages': {p: version(p) for p in ['onnx', 'onnxruntime', 'numpy', 'scipy', 'shapely', 'psutil']},
        'training_protocol_sha256': sha(dest / 'training/protocol.json'),
        'old_baseline_checkpoint_sha256': cfg['baseline_checkpoint_sha256'], 'test_used_for_selection': False}
    path = dest / 'execution_manifest.json'
    if path.exists():
        if read(path) != value:
            raise ValueError('Restored OBB study sources, data or environment changed')
    else:
        save(path, value)
        for name in value['sources']:
            target = dest / 'source_snapshot' / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / name, target)
    return value


def validate():
    value = read(folder() / 'execution_manifest.json')
    if value['sources'] != sources() or value['policy'] != config() or value['dataset_sha256'] != sha(folder() / 'dataset.json'):
        raise ValueError('Immutable OBB study changed')
    return value
