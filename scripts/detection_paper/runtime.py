"""Frozen YOLO output and selected OCR adapters, without GT access."""
from .common import config, model_path


def detector(kind, ap=False):
    from plate_detection.runtime import PlateDetector
    cfg = config()
    return PlateDetector(model_path(kind), size=640,
        confidence=cfg['ap_confidence'] if ap else cfg['confidence'],
        max_det=cfg['ap_max_det'] if ap else cfg['operating_max_det'], threads=cfg['threads'])


def full_pipeline(kind, spec):
    from plate_detection.runtime import crop_plate
    from scripts.paper_release.common import pipeline
    from ocr.metrics import normalize
    det = detector(kind); ocr = pipeline(spec, config()['threads'])
    padding = config()['crop_padding']
    def infer(image):
        rows = []
        for p in det(image):
            crop, _ = crop_plate(image, p['quad'], padding)
            rows.append({**p, 'text': normalize(ocr(crop)['text'])})
        return rows
    return infer
