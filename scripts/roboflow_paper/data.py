"""Rebuild exactly the old normalization recipe on D:, prove relocated lineage."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import shutil

from .common import ROOT, config, folder, read, save, sha, signature, state


def run():
    import cv2
    import numpy as np
    import yaml
    from plate_detection.data import read_image, dataset_signature
    cfg = config(); dest = folder(); report = read(dest / 'source_audit.json')
    if not report['ready'] or report['usable_counts'] != cfg['expected_counts']:
        raise ValueError('Original source label audit failed')
    if sum(len(r['boxes']) for r in report['records']) != cfg['expected_boxes']:
        raise ValueError('Wrong source boxes')
    output = dest / 'dataset'; rows = []
    for i, row in enumerate(report['records'], 1):
        relative = Path(row['relative']); left, top, right, bottom = row['padding_ltrb']
        q = np.asarray(row['boxes'], dtype=float).reshape(-1, 4, 2)
        if sha(row['image']) != row['image_sha256'] or sha(row['label']) != row['label_sha256']:
            raise ValueError('Original raw image or label changed')
        if any((left, top, right, bottom)):
            relative = relative.with_suffix('.png')
        image_path = output / row['split'] / 'images' / relative
        label = output / row['split'] / 'labels' / relative.with_suffix('.txt')
        image_path.parent.mkdir(parents=True, exist_ok=True); label.parent.mkdir(parents=True, exist_ok=True)
        if any((left, top, right, bottom)):
            original = read_image(row['image']); h, w = original.shape[:2]
            padded = cv2.copyMakeBorder(original, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            encoded = cv2.imencode('.png', padded)[1].tobytes()
            if image_path.exists() and image_path.read_bytes() != encoded:
                raise ValueError('Prepared padded pixels changed')
            if not image_path.exists():
                image_path.write_bytes(encoded)
            q = (q * [w, h] + [left, top]) / [w + left + right, h + top + bottom]
            if not np.array_equal(read_image(image_path)[top:top+h, left:left+w], original):
                raise ValueError('Padding did not preserve original pixels')
        else:
            if image_path.exists() and sha(image_path) != row['image_sha256']:
                raise ValueError('Prepared source image changed')
            if not image_path.exists():
                shutil.copy2(row['image'], image_path)
        q = q.clip(0, 1)
        text = ''.join('0 ' + ' '.join(f'{v:.8f}' for xy in box for v in xy) + '\n' for box in q)
        if label.exists() and label.read_text(encoding='utf-8') != text:
            raise ValueError('Prepared label changed')
        if not label.exists():
            label.write_text(text, encoding='utf-8')
        pixels = read_image(image_path); h, w = pixels.shape[:2]
        # Use the rounded saved label for GT, exactly as model training did.
        actual = np.asarray([[float(v) for v in line.split()[1:]] for line in text.splitlines()]).reshape(-1, 4, 2)
        rows.append({'id': str(image_path.relative_to(output).as_posix()), 'split': row['split'], 'path': str(image_path),
            'source': row['image'], 'source_sha256': row['image_sha256'], 'image_sha256': sha(image_path),
            'label_sha256': sha(label), 'label': str(label), 'family': row['family'],
            'GT': (actual * [w, h]).tolist(), 'padding_ltrb': row['padding_ltrb']})
        if i % 100 == 0 or i == len(report['records']):
            state('normalize_and_verify_OBB', i, len(report['records']))
    data = {'path': str(output.resolve()), 'train': 'train/images', 'val': 'val/images', 'test': 'test/images', 'names': {0: 'license-plate'}}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'data.yaml').write_text(yaml.safe_dump(data, allow_unicode=True), encoding='utf-8')
    save(output / 'source_audit.json', report)
    # Recover the old digest by reconstructing only its path-bearing files in memory.
    # Historical files used D:\DUT\NCKH\dataset; file hashes for image/labels are unchanged.
    old_root = r'D:\DUT\NCKH\dataset'; old_source = old_root + r'\Vietnamese-License-Plate-1'
    old_dataset = old_root + r'\runs\plate_detection\dataset'
    new_source = str((dest / 'sources/roboflow_v1').resolve())
    def old_paths(value):
        if isinstance(value, dict):
            return {k: old_paths(v) for k, v in value.items()}
        if isinstance(value, list):
            return [old_paths(v) for v in value]
        if isinstance(value, str) and value.startswith(new_source):
            return old_source + value[len(new_source):]
        return value
    import hashlib, json
    legacy_report = old_paths(report)
    legacy_audit = json.dumps(legacy_report, ensure_ascii=False, indent=2) + '\n'
    legacy_yaml = yaml.safe_dump({**data, 'path': old_dataset}, allow_unicode=True)
    files = [output / 'data.yaml', output / 'source_audit.json']
    for split in ['train', 'val', 'test']:
        files += sorted(p for p in (output / split).rglob('*') if p.is_file() and p.suffix != '.cache')
    hashes = {}
    for p in files:
        name = p.relative_to(output).as_posix()
        hashes[name] = hashlib.sha256(legacy_yaml.encode()).hexdigest() if name == 'data.yaml' else (
            hashlib.sha256(legacy_audit.encode()).hexdigest() if name == 'source_audit.json' else sha(p))
    canonical = hashlib.sha256('\n'.join(f'{p.relative_to(output).as_posix()}:{hashes[p.relative_to(output).as_posix()]}' for p in files).encode()).hexdigest()
    value = {'counts': dict(Counter(r['split'] for r in rows)), 'boxes': sum(len(r['GT']) for r in rows),
        'rows': rows, 'source_archive_sha256': cfg['expected_archive_sha256'],
        'normalized_pixels_and_labels_verified': True, 'historical_canonical_signature': canonical,
        'historical_signature_matches': canonical == cfg['historical_dataset_signature'],
        'current_signature': dataset_signature(output), 'identity_independence_certified': False,
        'source': 'Roboflow public v1, CC BY 4.0; original 640x640 stretch and offline augmentation retained'}
    value['fingerprint'] = signature(value)
    path = dest / 'dataset.json'
    if path.exists() and read(path) != value:
        raise ValueError('Existing normalized detector data manifest changed')
    save(path, value)
    save(output / 'normalization_check.json', {'ready': True, 'dataset_signature': value['current_signature'],
        'counts': value['counts'], 'boxes': value['boxes'], 'pixels_verified': True, 'labels_verified': True,
        'historical_canonical_signature': canonical, 'historical_signature_matches': value['historical_signature_matches']})
    return value


if __name__ == '__main__':
    d = run(); print({k: d[k] for k in ['counts', 'boxes', 'historical_signature_matches', 'historical_canonical_signature']})
