"""Resumable source-AABB diagnostics and independent-process five-round timing."""
import argparse
import math
from pathlib import Path
import random
import statistics
import time

from .common import config, folder, read, save, sha, signature, state, memory, validate
from .metrics import aabb_quad, envelope, average_precision, operating, text_scores


def rows_for(split):
    rows = [r for r in read(folder() / 'full_scene/dataset.json')['rows'] if r['split'] == split]
    if not rows:
        raise ValueError('Empty ' + split)
    return rows


def image(row):
    from plate_detection.data import read_image
    if sha(row['path']) != row['image_sha256']:
        raise ValueError('Full-scene input changed: ' + row['id'])
    return read_image(row['path'])


def setup():
    import cv2
    import psutil
    from ocr import cpu_protocol
    validate(); memory(config()['memory_start_min_gib'])
    context = cpu_protocol.apply(); cv2.setNumThreads(1)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    return context


def ap_worker(kind, split):
    from .runtime import detector
    setup(); cfg = config(); dest = folder() / 'ap' / split / (kind + '.json')
    ledger_path = dest.with_suffix('.partial.json')
    manifest_sha = sha(folder() / 'execution_manifest.json')
    rows = rows_for(split); infer = detector(kind, ap=True)
    ledger = read(ledger_path) if ledger_path.exists() else {'manifest_sha256': manifest_sha, 'records': {}}
    if ledger['manifest_sha256'] != manifest_sha:
        raise ValueError('AP partial receipt has different provenance')
    for i, row in enumerate(rows, 1):
        if row['id'] not in ledger['records']:
            predictions = infer(image(row))
            projected = [{**p, 'oriented_quad': p['quad'], 'quad': envelope(p['quad'])} for p in predictions]
            ledger['records'][row['id']] = {'id': row['id'], 'image_sha256': row['image_sha256'],
                'gt': [aabb_quad(g['bbox']) for g in row['plates']], 'predictions': projected}
        if i % 16 == 0 or i == len(rows):
            memory(); save(ledger_path, ledger); state('source_AABB_AP_' + split, i, len(rows), model='YOLO_' + kind,
                model_progress_percent=round(100 * i / len(rows), 2))
    records = [ledger['records'][r['id']] for r in rows]
    value = {'manifest_sha256': manifest_sha, 'kind': kind, 'split': split, 'images': len(rows),
        'records': records, 'AP': average_precision(records),
        'operating': operating(records, cfg['confidence'], cfg['operating_max_det'], cfg['match_iou']),
        'metric_geometry': 'AABB envelope of predicted OBB versus original source AABB',
        'is_OBB_mAP': False, 'ground_truth_completeness_verified': False,
        'timing_scope': 'accuracy only; these inference calls are not formal timing evidence'}
    save(dest, value)
    return value


def tasks():
    registry = read(folder() / 'selected_registry.json')
    result = {f'detector_{k}': {'kind': k, 'scope': 'detector'} for k in config()['model_hashes']}
    result.update({f'full_{name}': {'kind': 'fp32', 'scope': 'full', 'ocr': name} for name in registry})
    # Change only the outer detector precision: OCR stays exactly the selected FP32 Viet.
    result.update({f'full_VietLPR_v1_YOLO_{kind}': {'kind': kind, 'scope': 'full', 'ocr': 'VietLPR_v1'}
        for kind in ['int8', 'int4']})
    return result


def timing_worker(name, index):
    from .runtime import detector, full_pipeline
    from ocr import cpu_protocol
    from scripts.vietlpr_paper_benchmark import quiet_power
    context = setup(); cfg = config(); task = tasks()[name]
    path = folder() / 'passes' / name / f'round_{index + 1}.json'
    rows = rows_for('test'); pixels = [image(r) for r in rows]; warm = image(rows_for('val')[0]); memory()
    infer = detector(task['kind']) if task['scope'] == 'detector' else full_pipeline(task['kind'],
        read(folder() / 'selected_registry.json')[task['ocr']])
    power = quiet_power()
    if power['ac'] is False:
        raise ValueError('Formal CPU benchmark requires AC')
    for _ in range(cfg['warmup']):
        infer(warm)
    memory(); order = list(range(len(rows))); random.Random(cfg['seed'] + index).shuffle(order)
    values = [None] * len(rows); prior = len(list((folder() / 'passes').glob('*/round_[0-9].json')))
    for step, number in enumerate(order, 1):
        # Only actual full inference is inside this clock. No file read, hashing, GT,
        # state JSON, memory guard or crop/prediction caching enters this interval.
        begin = time.perf_counter_ns(); predictions = infer(pixels[number]); elapsed = (time.perf_counter_ns() - begin) / 1e6
        values[number] = {'id': rows[number]['id'], 'image_sha256': rows[number]['image_sha256'],
            'predictions': predictions, 'time_ms': elapsed}
        if step % 16 == 0 or step == len(rows):
            memory(); state('benchmark_full_scene', prior * len(rows) + step, len(tasks()) * cfg['rounds'] * len(rows),
                model=name, round=index + 1, images=step, images_per_round=len(rows),
                model_progress_percent=round(100 * (index * len(rows) + step) / (cfg['rounds'] * len(rows)), 2))
            save(path.with_suffix('.partial.json'), {'status': 'partial_not_accepted_for_final_timing',
                'task': task, 'name': name, 'round': index + 1, 'completed': step, 'total': len(rows)})
    if power != quiet_power():
        raise ValueError('Power state changed during measured pass')
    cpu_protocol.check(context)
    save(path, {'status': 'complete', 'task': task, 'name': name, 'round': index + 1, 'cpu': context, 'power': power,
        'manifest_sha256': sha(folder() / 'execution_manifest.json'), 'records': values})


def collect():
    cfg = config(); rows = rows_for('test'); outputs = []
    for name, task in tasks().items():
        paths = [folder() / 'passes' / name / f'round_{i+1}.json' for i in range(cfg['rounds'])]
        if not all(p.exists() for p in paths):
            continue
        passes = [read(p) for p in paths]; first = passes[0]['records']
        comparable = lambda v: [(r['id'], r['image_sha256'], r['predictions']) for r in v['records']]
        for i, value in enumerate(passes):
            if (value['manifest_sha256'] != sha(folder() / 'execution_manifest.json') or value['round'] != i + 1
                    or value['name'] != name or value['task'] != task or len(value['records']) != len(rows)):
                raise ValueError('Timing pass provenance mismatch')
            if comparable(value) != comparable(passes[0]):
                raise ValueError('Nondeterministic predictions across repeated passes')
            for measured, row in zip(value['records'], rows, strict=True):
                if measured['id'] != row['id'] or measured['image_sha256'] != row['image_sha256']:
                    raise ValueError('Timing image identity mismatch')
                if not math.isfinite(measured['time_ms']) or measured['time_ms'] <= 0:
                    raise ValueError('Nonpositive/nonfinite timing')
        means = [statistics.mean(r['time_ms'] for r in p['records']) for p in passes]
        speed = statistics.mean(means)
        base = {'name': name, **task, 'Speed': speed, 'Speed_std': statistics.stdev(means), 'FPS': 1000 / speed,
            'round_mean_ms': means, 'full_scene_images': len(rows), 'timing_unit': 'ms per full-scene image',
            'test_used_for_selection': False, 'source_annotations_human_completed': False}
        if task['scope'] == 'full':
            records = [{'plates': [{'quad': aabb_quad(g['bbox']), 'text': g['text']} for g in row['plates']],
                'predictions': [{**p, 'oriented_quad': p['quad'], 'quad': envelope(p['quad'])} for p in measured['predictions']]}
                for row, measured in zip(rows, first, strict=True)]
            base.update(text_scores(records, cfg['match_iou']))
        else:
            base['quality'] = read(folder() / 'ap/test' / (task['kind'] + '.json'))['operating']
        outputs.append(base)
    save(folder() / 'results.json', outputs)
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['ap', 'timing'])
    parser.add_argument('--kind'); parser.add_argument('--split', choices=['val', 'test']); parser.add_argument('--name')
    parser.add_argument('--round', type=int, default=0); args = parser.parse_args()
    if args.action == 'ap':
        ap_worker(args.kind, args.split)
    else:
        timing_worker(args.name, args.round)
