"""Exact convex polygon IoU, confidence-ranked 101-point AP, geometry-only pairing.

Single-class non-crowd GT. AP uses greedy unmatched maximum-IoU pairing in
descending confidence order per image, then a global precision envelope.
Operating P/R and full-system text use maximum-cardinality Hungarian pairing.
These definitions are explicit; no legacy ProbIoU scores are imported.
"""
import math
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment


def polygon(points):
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('Expected finite whole-object quad')
    hull = cv2.convexHull(points).reshape(-1, 2)
    if len(hull) != 4 or cv2.contourArea(hull) <= 0:
        raise ValueError('Degenerate ground truth or prediction')
    return hull


def aabb_quad(box):
    x1, y1, x2, y2 = map(float, box)
    if not all(math.isfinite(v) for v in box) or not x1 < x2 or not y1 < y2:
        raise ValueError('Invalid XYXY box')
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def envelope(quad):
    q = polygon(quad)
    return aabb_quad([float(q[:, 0].min()), float(q[:, 1].min()),
        float(q[:, 0].max()), float(q[:, 1].max())])


def iou(a, b):
    a, b = polygon(a), polygon(b)
    intersection = float(cv2.intersectConvexConvex(a, b)[0])
    return min(1., max(0., intersection / max(1e-12, cv2.contourArea(a) + cv2.contourArea(b) - intersection)))


def pair(actual, predicted, threshold=.5):
    if not actual or not predicted:
        return {}
    matrix = np.array([[iou(g, p['quad']) for p in predicted] for g in actual])
    utility = (matrix >= threshold) * (min(matrix.shape) + 1.) + matrix
    gs, ps = linear_sum_assignment(-utility)
    return {int(g): int(p) for g, p in zip(gs, ps) if matrix[g, p] >= threshold}


def operating(records, confidence=.25, max_det=20, threshold=.5):
    tp = fp = fn = 0
    for r in records:
        pred = sorted([p for p in r['predictions'] if p['confidence'] >= confidence],
            key=lambda p: -p['confidence'])[:max_det]
        matched = pair(r['gt'], pred, threshold)
        tp += len(matched); fp += len(pred) - len(matched); fn += len(r['gt']) - len(matched)
    return {'TP': tp, 'FP': fp, 'FN': fn, 'Precision': 100 * tp / max(1, tp + fp),
        'Recall': 100 * tp / max(1, tp + fn), 'confidence': confidence, 'max_det': max_det, 'match_iou': threshold}


def average_precision(records, thresholds=None):
    thresholds = np.arange(.5, .951, .05) if thresholds is None else thresholds
    n_gt = sum(len(r['gt']) for r in records)
    if n_gt == 0:
        raise ValueError('AP requires at least one ground-truth object')
    results = []
    for threshold in thresholds:
        scored = []
        for index, r in enumerate(records):
            pred = sorted(r['predictions'], key=lambda p: -p['confidence'])[:300]
            used = set()
            for order, p in enumerate(pred):
                eligible = [(iou(g, p['quad']), j) for j, g in enumerate(r['gt']) if j not in used]
                best, target = max(eligible, default=(0., -1))
                tp = target >= 0 and best + 1e-12 >= threshold
                if tp:
                    used.add(target)
                scored.append((p['confidence'], index, order, int(tp)))
        scored.sort(key=lambda r: (-r[0], r[1], r[2]))
        tp = np.cumsum([s[3] for s in scored]); fp = np.cumsum([1 - s[3] for s in scored])
        recall = tp / n_gt; precision = tp / np.maximum(tp + fp, 1)
        if len(precision):
            precision = np.maximum.accumulate(precision[::-1])[::-1]
        values = []
        for r in np.linspace(0, 1, 101):
            positions = np.flatnonzero(recall >= r)
            values.append(float(precision[positions[0]]) if len(positions) else 0.)
        results.append({'iou': round(float(threshold), 2), 'AP': 100 * float(np.mean(values)),
            'matched': int(tp[-1]) if len(tp) else 0, 'GT': n_gt})
    return {'AP50': results[0]['AP'], 'AP50_95': float(np.mean([r['AP'] for r in results])),
        'per_threshold': results, 'definition': '101-point mean precision envelope, non-crowd single class, maxDet=300; exact polygon intersection'}


def text_scores(records, threshold=.5):
    from ocr.metrics import edit_distance, normalize
    correct = characters = errors = plates = tp = fp = fn = 0
    for r in records:
        actual, predictions = r['plates'], r['predictions']
        matched = pair([p['quad'] for p in actual], predictions, threshold)
        plates += len(actual); tp += len(matched)
        fp += len(predictions) - len(matched); fn += len(actual) - len(matched)
        for i, gt in enumerate(actual):
            expected = normalize(gt['text'])
            if not expected:
                raise ValueError('Missing source plate text')
            prediction = normalize(predictions[matched[i]]['text']) if i in matched else ''
            correct += int(prediction == expected); characters += len(expected)
            errors += edit_distance(expected, prediction)
        errors += sum(len(normalize(p['text'])) for j, p in enumerate(predictions) if j not in matched.values())
    if not plates:
        raise ValueError('No annotated plates')
    return {'ACC': 100 * correct / plates, 'CER': 100 * errors / characters, 'correct': correct,
        'samples': plates, 'character_errors': errors, 'reference_characters': characters,
        'TP': tp, 'FP': fp, 'FN': fn, 'matching': 'geometry only; false-positive text counted as insertions'}
