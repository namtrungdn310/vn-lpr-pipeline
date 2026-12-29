"""Recover full source scenes, keep OCR splits, merge source annotations by pixels."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import zipfile

from .common import ROOT, config, folder, read, save, sha, signature, state, memory
from .acquire import ARCHIVE, EXPECTED


def retained():
    root = ROOT / config()['ocr_dataset']
    manifest = read(root / 'manifest.json')
    if sha(root / 'samples.jsonl') != manifest['files']['samples.jsonl']:
        raise ValueError('OCR sample mapping changed')
    return [json.loads(s) for s in (root / 'samples.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]


def run():
    import cv2
    import numpy as np
    from dataset_preparation.vnlp import parse_name
    cv2.setNumThreads(1); memory(6)
    dest = folder() / 'full_scene'; dest.mkdir(parents=True, exist_ok=True)
    samples = retained(); mapping = {s['source']: s for s in samples}
    inputs = {'raw_sha256': EXPECTED, 'samples_sha256': sha(ROOT / config()['ocr_dataset'] / 'samples.jsonl'),
        'source_reviews_sha256': sha(ROOT / 'metadata/vnlp/source_reviews.json')}
    ready = dest / 'dataset.json'
    if ready.exists():
        data = read(ready)
        if data['inputs'] != inputs:
            raise ValueError('Full-scene source mapping changed')
        for row in data['rows']:
            if sha(row['path']) != row['image_sha256']:
                raise ValueError('Recovered full-scene pixels changed')
        return data
    if sha(ARCHIVE) != EXPECTED:
        raise ValueError('Raw source differs from the original OCR preparation')
    reviews = read(ROOT / 'metadata/vnlp/source_reviews.json')
    corrections = {r['source']: r for r in reviews['corrections']}
    cache = dest / 'raw_inventory.json'
    if cache.exists():
        cached = read(cache)
        if cached['inputs'] != inputs:
            raise ValueError('Inventory cache has different inputs')
        inventory = cached['rows']
    else:
        with zipfile.ZipFile(ARCHIVE) as archive:
            names = [m.filename for m in archive.infolist() if m.filename.lower().endswith('.jpg')]
            if len(names) != 37297 or len(names) != len(set(names)):
                raise ValueError('Unexpected source inventory')
            def inspect(name):
                row = parse_name(name); content = archive.read(name)
                pixels = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                if pixels is None:
                    raise ValueError('Cannot decode ' + name)
                h, w = pixels.shape[:2]; x1, y1, x2, y2 = row['bbox']
                if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
                    raise ValueError('Source box is not valid XYXY: ' + name)
                image_sha = hashlib.sha256(content).hexdigest()
                pixel_sha = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()
                if name in mapping:
                    sample = mapping[name]
                    if image_sha != sample['image_sha256'] or pixel_sha != sample['image_pixel_sha256']:
                        raise ValueError('Full-scene image differs from curated source: ' + name)
                    row['text'] = sample['text']
                elif name in corrections:
                    if image_sha != corrections[name]['image_sha256']:
                        raise ValueError('Source correction image mismatch')
                    row['text'] = corrections[name]['text']
                row.update(image_sha256=image_sha, pixel_sha256=pixel_sha, size=[w, h])
                return row
            inventory = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                for i, row in enumerate(pool.map(inspect, names), 1):
                    inventory.append(row)
                    if i % 200 == 0 or i == len(names):
                        memory(); state('audit_raw_scenes', i, len(names))
            save(cache, {'inputs': inputs, 'rows': inventory})
    by_pixels = defaultdict(list)
    for row in inventory:
        by_pixels[row['pixel_sha256']].append(row)
    text_splits = defaultdict(set)
    for s in samples:
        text_splits[s['text']].add(s['split'])
    rows = []; quarantined = []; seen = set()
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sample in samples:
            pixel = sample['image_pixel_sha256']
            if pixel in seen:
                continue
            seen.add(pixel); source_rows = by_pixels[pixel]
            members = [mapping[r['source']] for r in source_rows if r['source'] in mapping]
            splits = {m['split'] for m in members}; groups = {m['group_id'] for m in members}
            reason = []
            if len(splits) != 1:
                reason.append('same_full_scene_in_different_ocr_splits')
            split = sample['split']; plates = {}
            for source in source_rows:
                key = tuple(source['bbox'])
                if key in plates and plates[key]['text'] != source['text']:
                    reason.append('conflicting_text_for_same_source_box')
                plates[key] = {'bbox': source['bbox'], 'text': source['text'], 'source': source['source'],
                    'text_origin': 'curated_source' if source['source'] in mapping else 'original_filename_annotation'}
                if text_splits[source['text']] - {split}:
                    reason.append('another_annotated_plate_belongs_to_other_ocr_split')
            if reason:
                quarantined.append({'source': sample['source'], 'pixel_sha256': pixel, 'reason': sorted(set(reason))})
                continue
            target = dest / 'images' / (pixel + '.jpg'); content = archive.read(sample['source'])
            if target.exists() and sha(target) != sample['image_sha256']:
                raise ValueError('Existing full scene changed')
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(content)
            row = {'id': pixel, 'path': str(target), 'image_sha256': sample['image_sha256'],
                'pixel_sha256': pixel, 'source': sample['source'], 'source_aliases': [r['source'] for r in source_rows],
                'split': split, 'ocr_groups': sorted(groups), 'plates': list(plates.values()),
                'ground_truth_geometry': 'source_AABB_XYXY', 'all_visible_plates_human_reviewed': False}
            rows.append(row)
    value = {'schema': 1, 'inputs': inputs, 'source_images': len(inventory), 'retained_ocr_crops': len(samples),
        'rows': rows, 'quarantined': quarantined,
        'counts': dict(Counter(r['split'] for r in rows)),
        'plates': dict(Counter(r['split'] for r in rows for _ in r['plates'])),
        'not_rotated_gt': True, 'source_annotation_completeness_verified': False,
        'ocr_splits_preserved': True, 'new_independent_capture': False}
    value['fingerprint'] = signature(value); save(ready, value)
    save(dest / 'annotation_requirements.json', {
        'status': 'needs_review', 'OBB_training_allowed': False,
        'reasons': ['Original VNLP supplies AABB only, not oriented plate boundaries.',
            'All visible plates and source text must be verified before final paper full-system P/R.',
            'OCR same-scene/same-identity separation must also include detector pretraining data.'],
        'diagnostic_allowed': 'AABB envelope of predicted OBB versus original source AABB, explicitly named.'})
    state('full_scenes_ready', len(rows), len(rows), counts=value['counts'])
    return value


if __name__ == '__main__':
    run()
