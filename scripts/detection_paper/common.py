import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/detection/paper_study.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def config():
    return read(CONFIG)


def folder():
    path = Path(config()['output']); path.mkdir(parents=True, exist_ok=True)
    return path


def state(phase, done=0, total=0, **extra):
    save(folder() / 'state.json', {'status': 'running', 'phase': phase, 'completed': done, 'total': total,
        'progress_percent': round(100 * done / total, 2) if total else 0,
        'pid': os.getpid(), 'updated': time.time(), **extra})


def memory(required=None):
    from scripts.training_memory_preflight import memory_snapshot
    cfg = config(); value = memory_snapshot()
    required = required if required is not None else cfg['memory_available_min_gib']
    if value['available_gib'] < required or value['commit_used_gib'] / value['commit_limit_gib'] >= cfg['memory_commit_fraction']:
        raise RuntimeError('Paused before memory exhaustion; saved work can resume: ' + str(value))
    return value


def model_path(kind):
    path = ROOT / 'runs/plate_detection/yolo26n_obb/quantization' / kind / 'model.onnx'
    if sha(path) != config()['model_hashes'][kind]:
        raise ValueError('Frozen detector graph changed: ' + kind)
    return path


def sources():
    paths = list(Path(__file__).parent.glob('*.py')) + [CONFIG,
        ROOT / 'plate_detection/runtime.py', ROOT / 'plate_detection/data.py', ROOT / 'ocr/cpu_protocol.py']
    paths += sorted((ROOT / 'scripts/paper_release').glob('*.py'))
    paths += sorted((ROOT / 'ocr').rglob('*.py'))
    paths += sorted((ROOT / 'third_party/PaddleOCR_suite').rglob('*.py'))
    paths += sorted((ROOT / 'scripts').glob('*runtime.py'))
    paths += [ROOT / 'configs/ocr/vnlp_training.json', ROOT / 'scripts/plate_row_layout.py']
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in set(paths)}


def freeze():
    import shutil
    cfg = config(); dest = folder(); release = ROOT / cfg['ocr_release']
    from scripts.paper_release.benchmark import validate_execution, validate_selection
    validate_execution(release); registry = read(release / 'selected_registry.json'); validate_selection(release, registry)
    value = {'config': cfg, 'sources': sources(), 'dataset_sha256': sha(dest / 'full_scene/dataset.json'),
        'selected_registry_sha256': sha(release / 'selected_registry.json'),
        'detectors': {k: {'path': str(model_path(k)), 'sha256': v} for k, v in cfg['model_hashes'].items()},
        'test_used_to_select_or_finetune': False}
    path = dest / 'execution_manifest.json'
    if path.exists():
        if read(path) != value:
            raise ValueError('Study inputs/code changed; do not reuse measured passes')
    else:
        save(path, value)
        for name in value['sources']:
            target = dest / 'source_snapshot' / name
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / name, target)
        shutil.copy2(release / 'selected_registry.json', dest / 'selected_registry.json')
    return value


def validate():
    saved = read(folder() / 'execution_manifest.json')
    if saved['sources'] != sources() or saved['config'] != config():
        raise ValueError('Study sources/config changed after lock')
    if sha(folder() / 'full_scene/dataset.json') != saved['dataset_sha256']:
        raise ValueError('Full-scene dataset changed after lock')
    if sha(folder() / 'selected_registry.json') != saved['selected_registry_sha256']:
        raise ValueError('OCR selection changed')
    for k in saved['detectors']:
        model_path(k)
    return saved
