"""One evaluator for all precisions: actual polygon IoU, complete per-image receipts."""
import argparse
import math
from pathlib import Path
import random
import statistics
import time

from .common import ROOT, config, folder, read, save, sha, signature, state, memory, cpu
from scripts.detection_paper.metrics import average_precision, operating


def rows_for(split):
    rows = [r for r in read(folder() / 'dataset.json')['rows'] if r['split'] == split]
    if not rows:
        raise ValueError('Empty detector split')
    return rows


def image(row):
    from plate_detection.data import read_image
    if sha(row['path']) != row['image_sha256'] or sha(row['label']) != row['label_sha256']:
        raise ValueError('Detector image/label changed')
    return read_image(row['path'])


def detector(path, ap=False):
    from plate_detection.runtime import PlateDetector
    cfg = config()
    return PlateDetector(path, size=cfg['size'], confidence=cfg['ap_confidence'] if ap else cfg['confidence'],
        max_det=cfg['ap_max_det'] if ap else cfg['max_det'], threads=cfg['threads'])


def protocol(path, split):
    from ocr.adaptation.benchmark import environment
    return {'model_sha256': sha(path), 'dataset_sha256': sha(folder() / 'dataset.json'),
        'policy_sha256': sha(ROOT / 'configs/detection/roboflow_paper.json'), 'split': split,
        'evaluator_sha256': sha(__file__), 'metric_sha256': sha(ROOT / 'scripts/detection_paper/metrics.py'),
        'runtime_sha256': sha(ROOT / 'plate_detection/runtime.py'), 'environment': environment()}


def assess(path, split, output):
    cfg = config(); expected = protocol(path, split); output = Path(output)
    if output.exists():
        value = read(output)
        if value['protocol'] != expected:
            raise ValueError('AP receipt no longer matches model/data/code/environment')
        return value
    cpu(); memory(6); rows = rows_for(split); infer = detector(path, ap=True)
    partial = output.with_suffix('.partial.json')
    ledger = read(partial) if partial.exists() else {'protocol': expected, 'records': {}}
    if ledger['protocol'] != expected:
        raise ValueError('Partial accuracy receipt changed')
    for i, row in enumerate(rows, 1):
        if row['id'] not in ledger['records']:
            predicted = infer(image(row))
            ledger['records'][row['id']] = {'id': row['id'], 'image_sha256': row['image_sha256'],
                'label_sha256': row['label_sha256'], 'gt': row['GT'], 'predictions': predicted}
        if i % 16 == 0 or i == len(rows):
            memory(); save(partial, ledger); state('exact_polygon_AP_' + split, i, len(rows), model=path.parent.name)
    records = [ledger['records'][r['id']] for r in rows]
    result = {'protocol': expected, 'AP': average_precision(records),
        'operating': operating(records, cfg['confidence'], cfg['max_det'], cfg['match_iou']),
        'records': records, 'images': len(rows), 'GT_objects': sum(len(r['GT']) for r in rows),
        'AP_geometry': 'exact rotated polygon intersection, not ProbIoU', 'selection_split': 'val',
        'test_used_for_selection': False}
    save(output, result); return result


def val_speed(path, output):
    cfg = config(); expected = protocol(path, 'val')
    output = Path(output)
    if output.exists():
        value = read(output)
        if value['protocol'] != expected:
            raise ValueError('Validation timing receipt changed')
        return value
    context = cpu(); memory(6); rows = rows_for('val'); pixels = [image(r) for r in rows]; infer = detector(path)
    for _ in range(cfg['warmup']):
        infer(pixels[0])
    order = list(range(len(rows))); random.Random(cfg['seed']).shuffle(order); times = [None] * len(rows)
    for i, index in enumerate(order, 1):
        begin = time.perf_counter_ns(); infer(pixels[index]); times[index] = (time.perf_counter_ns() - begin) / 1e6
        if i % 16 == 0 or i == len(rows):
            memory(); state('validation_latency_screen', i, len(rows), model=path.parent.name)
    from ocr.cpu_protocol import check
    check(context)
    value = {'protocol': expected, 'mean_ms': statistics.mean(times), 'times_ms': times,
        'image_ids': [r['id'] for r in rows], 'purpose': 'validation selection only; not the paper test latency'}
    save(output, value); return value


def timing(kind, index):
    from ocr.cpu_protocol import check
    from scripts.vietlpr_paper_benchmark import quiet_power
    cfg = config(); selected = read(folder() / 'selected_models.json'); spec = selected[kind]; path = Path(spec['path'])
    if sha(path) != spec['sha256']:
        raise ValueError('Selected graph changed before timing')
    context = cpu(); memory(6); rows = rows_for('test'); pixels = [image(r) for r in rows]
    warm = image(rows_for('val')[0]); infer = detector(path); memory()
    power = quiet_power()
    if power['ac'] is False:
        raise ValueError('CPU benchmark requires AC')
    for _ in range(cfg['warmup']):
        infer(warm)
    records = [None] * len(rows); order = list(range(len(rows))); random.Random(cfg['seed'] + index).shuffle(order)
    prior = len(list((folder() / 'passes').glob('*/round_[0-9].json')))
    for i, sample in enumerate(order, 1):
        begin = time.perf_counter_ns(); predicted = infer(pixels[sample]); elapsed = (time.perf_counter_ns() - begin) / 1e6
        records[sample] = {'id': rows[sample]['id'], 'image_sha256': rows[sample]['image_sha256'], 'predictions': predicted, 'time_ms': elapsed}
        if i % 16 == 0 or i == len(rows):
            memory(); state('detector_CPU_benchmark', prior * len(rows) + i, len(selected) * cfg['rounds'] * len(rows),
                model=kind, round=index + 1, model_progress_percent=round(100 * (index * len(rows) + i) / (cfg['rounds'] * len(rows)), 2))
    check(context)
    if power != quiet_power():
        raise ValueError('CPU power state changed')
    save(folder() / 'passes' / kind / f'round_{index+1}.json', {'kind': kind, 'round': index + 1, 'cpu': context, 'power': power,
        'protocol': protocol(path, 'test'), 'selection_sha256': sha(folder() / 'selected_models.json'), 'records': records})


def collect():
    cfg = config(); selected = read(folder() / 'selected_models.json'); rows = rows_for('test'); result = []
    for kind, spec in selected.items():
        paths = [folder() / 'passes' / kind / f'round_{i+1}.json' for i in range(cfg['rounds'])]
        if not all(p.exists() for p in paths):
            continue
        passes = [read(p) for p in paths]; first = passes[0]['records']
        for i, value in enumerate(passes):
            if value['kind'] != kind or value['round'] != i + 1 or value['protocol'] != protocol(Path(spec['path']), 'test') or value['selection_sha256'] != sha(folder() / 'selected_models.json'):
                raise ValueError('Final timing provenance differs')
            if value['cpu'] != passes[0]['cpu'] or value['power'] != passes[0]['power']:
                raise ValueError('CPU protocol changed between rounds')
            if [(r['id'], r['image_sha256']) for r in value['records']] != [(r['id'], r['image_sha256']) for r in rows]:
                raise ValueError('Timed image IDs differ')
            if [r['predictions'] for r in value['records']] != [r['predictions'] for r in first]:
                raise ValueError('Predictions vary between independent processes')
            if any(not math.isfinite(r['time_ms']) or r['time_ms'] <= 0 for r in value['records']):
                raise ValueError('Invalid per-image latency')
        ap = read(folder() / 'test' / (kind + '.json'))
        if ap['protocol'] != protocol(Path(spec['path']), 'test'):
            raise ValueError('Test AP receipt differs from timed graph')
        scores = operating([{'gt': r['GT'], 'predictions': m['predictions']} for r, m in zip(rows, first, strict=True)], cfg['confidence'], cfg['max_det'], cfg['match_iou'])
        if scores != ap['operating']:
            raise ValueError('Formal timing predictions disagree with accuracy predictions')
        means = [statistics.mean(r['time_ms'] for r in p['records']) for p in passes]; speed = statistics.mean(means)
        result.append({'Model': 'YOLO26n-OBB_' + kind, 'kind': kind, 'AP50': ap['AP']['AP50'], 'AP50_95': ap['AP']['AP50_95'],
            **scores, 'Speed': speed, 'Speed_std': statistics.stdev(means), 'FPS': 1000 / speed,
            'Size_MB': Path(spec['path']).stat().st_size / 1e6, 'round_mean_ms': means, 'quality_gate': spec['quality_gate'],
            'scope': spec['scope'], 'images': len(rows), 'objects': ap['GT_objects']})
    if result:
        slowest = max(r['Speed'] for r in result); result.sort(key=lambda r: (-r['AP50_95'], -r['Recall'], r['Speed']))
        for i, r in enumerate(result, 1):
            r.update(Rank=i, Speedup=slowest/r['Speed'])
    save(folder() / 'results.json', result); return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['ap', 'val-speed', 'timing'])
    parser.add_argument('--model', type=Path); parser.add_argument('--split', choices=['val', 'test']); parser.add_argument('--output', type=Path)
    parser.add_argument('--kind'); parser.add_argument('--round', type=int, default=0); args = parser.parse_args()
    if args.action == 'ap':
        assess(args.model, args.split, args.output)
    elif args.action == 'val-speed':
        val_speed(args.model, args.output)
    else:
        timing(args.kind, args.round)
