"""Check saved detector predictions with isolated official Ultralytics polygon AP.

This reads receipts only: no inference, training, quantization or test selection.
The pinned training installation remains Ultralytics8.4.14. Official8.4.231 is
loaded from an extracted wheel solely for independent geometry/matching/AP.
"""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(r'D:\training\vn-lpr-pipeline\runs\yolo26_obb_paper_20261210')
REFERENCE = BASE / 'sources/reference_evaluator/isolated'
SETTINGS = BASE / 'reference_evaluation/settings'
SETTINGS.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(SETTINGS)
os.environ['YOLO_AUTOINSTALL'] = 'false'
sys.path.insert(0, str(REFERENCE))


def audit(path):
    import cv2
    import numpy as np
    import ultralytics
    from ultralytics.utils.metrics import _polygon_intersection, _match_iou, ap_per_class
    from scripts.roboflow_paper.common import read, sha
    if ultralytics.__version__ != '8.4.231':
        raise ValueError('Reference evaluator version incorrect')
    value = read(path); matches = []; confidences = []; targets = []
    thresholds = np.arange(.5, .951, .05)
    for row in value['records']:
        actual = np.asarray(row['gt'], np.float32).reshape(-1, 4, 2)
        preds = sorted(row['predictions'], key=lambda p: -p['confidence'])[:300]
        quads = np.asarray([p['quad'] for p in preds], np.float32).reshape(-1, 4, 2)
        if len(actual) and len(quads):
            intersection = _polygon_intersection(actual, quads).astype(np.float64)
            gt_area = np.asarray([cv2.contourArea(q) for q in actual], np.float64)
            dt_area = np.asarray([cv2.contourArea(q) for q in quads], np.float64)
            iou = intersection / np.maximum(gt_area[:, None] + dt_area - intersection, 1e-12)
            matched = _match_iou(iou, thresholds)
        else:
            matched = np.zeros((len(preds), len(thresholds)), dtype=bool)
        matches.append(matched); confidences.extend(p['confidence'] for p in preds); targets.extend([0] * len(actual))
    matrix = np.concatenate(matches, axis=0)
    result = ap_per_class(matrix, np.asarray(confidences), np.zeros(len(confidences)), np.asarray(targets), plot=False)
    ap = result[5][0] * 100
    own = np.asarray([r['AP'] for r in value['AP']['per_threshold']])
    difference = ap - own
    return {'receipt': str(path), 'receipt_sha256': sha(path), 'reference_version': ultralytics.__version__,
        'official_AP50': float(ap[0]), 'official_AP50_95': float(ap.mean()),
        'per_threshold_delta_pp': difference.tolist(), 'max_absolute_delta_pp': float(np.abs(difference).max()),
        'matched_within_1e_minus_6_pp': bool(np.allclose(ap, own, rtol=0, atol=1e-6)),
        'reference_source_sha256': sha(REFERENCE / 'ultralytics/utils/metrics.py'),
        'method': 'Official polygon intersection, confidence-ranked matching and COCO101 AP on the identical frozen predictions and GT.'}


def run(paths, output):
    from scripts.roboflow_paper.common import save, sha
    values = [audit(Path(p)) for p in paths]
    report = {'status': 'passed' if all(v['matched_within_1e_minus_6_pp'] for v in values) else 'requires_numeric_review',
        'results': values, 'script_sha256': sha(__file__), 'inference_performed': False,
        'training_environment_updated': False, 'test_used_for_selection': False}
    save(output, report); return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('receipts', nargs='+'); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); value = run(args.receipts, args.output)
    print({k: v for k, v in value.items() if k != 'results'})
    for result in value['results']:
        print(result['receipt'], result['max_absolute_delta_pp'], result['matched_within_1e_minus_6_pp'])
