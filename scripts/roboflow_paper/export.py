"""Export the validation-selected fresh checkpoint, and compare native/ONNX boxes."""
import os
from pathlib import Path
import shutil

from .common import ROOT, config, folder, read, save, sha, state, memory


def export_one(checkpoint, name):
    import torch
    import onnx
    from ultralytics import YOLO
    from plate_detection.runtime import letterbox, PlateDetector
    from plate_detection.data import read_image
    from plate_detection.train import compare_outputs
    dest = folder() / 'FP32_candidates' / name; dest.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint); checkpoint_sha = sha(checkpoint)
    proof = dest / 'export_parity.json'
    if proof.exists():
        result = read(proof)
        if result['checkpoint_sha256'] != checkpoint_sha or result['onnx_sha256'] != sha(dest / 'model.onnx'):
            raise ValueError('Exported source model changed')
        return result
    memory(6); state('export_and_verify_FP32')
    settings = folder() / 'ultralytics_settings'; settings.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(settings); os.environ['YOLO_AUTOINSTALL'] = 'false'
    model = YOLO(str(checkpoint), task='obb')
    if model.task != 'obb' or list(model.names.values()) != ['license-plate']:
        raise ValueError('Expected a one-class oriented plate detector')
    native = Path(model.export(format='onnx', imgsz=640, batch=1, dynamic=False, half=False,
        simplify=False, opset=17, nms=False, device='cpu'))
    target = dest / 'model.onnx'; shutil.copy2(native, target); onnx.checker.check_model(str(target))
    engine = PlateDetector(target, size=640, confidence=config()['confidence'], max_det=config()['max_det'], threads=4)
    rows = [r for r in read(folder() / 'dataset.json')['rows'] if r['split'] == 'val'][:8]; checks = []
    model.model.float().cpu().eval()
    for row in rows:
        tensor = letterbox(read_image(row['path']), 640)[0]
        with torch.no_grad():
            predicted = model.model(torch.from_numpy(tensor))
        predicted = predicted[0] if isinstance(predicted, (tuple, list)) else predicted
        actual = engine.engine.run(None, {engine.input: tensor})[0]
        count, error = compare_outputs(predicted.detach().numpy(), actual, config()['confidence'])
        checks.append({'id': row['id'], 'image_sha256': row['image_sha256'], 'matched_boxes': count, 'max_score_error': error})
    if not sum(r['matched_boxes'] for r in checks):
        raise ValueError('No actual detected validation object in export parity checks')
    value = {'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_sha,
        'onnx_sha256': sha(target), 'precision': 'FP32', 'checks': checks, 'selection_split': 'val', 'test_used': False,
        'input': [1, 3, 640, 640], 'output': 'one-to-one cx,cy,w,h,score,class,angle', 'ONNX_opset': 17}
    save(proof, value); return value


def run():
    from .evaluate import assess
    selected = read(folder() / 'training/paper_selection.json')
    if sha(selected['checkpoint']) != selected['checkpoint_sha256']:
        raise ValueError('Native selected checkpoint changed')
    candidates = []
    for name in config()['export_checkpoint_candidates']:
        checkpoint = folder() / 'training/weights' / name
        if not checkpoint.exists():
            raise ValueError('Expected saved checkpoint missing: ' + name)
        proof = export_one(checkpoint, checkpoint.stem)
        graph = folder() / 'FP32_candidates' / checkpoint.stem / 'model.onnx'
        scores = assess(graph, 'val', graph.parent / 'val.json')
        candidates.append({'name': checkpoint.stem, 'path': str(graph), 'proof': proof,
            'validation': {'AP': scores['AP'], 'operating': scores['operating']}})
    best = max(candidates, key=lambda c: (c['validation']['AP']['AP50_95'],
        c['validation']['operating']['Recall'], c['validation']['AP']['AP50']))
    target = folder() / 'models/fp32/model.onnx'; target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and sha(target) != best['proof']['onnx_sha256']:
        raise ValueError('FP32 checkpoint selection changed after freeze')
    if not target.exists():
        shutil.copy2(best['path'], target)
    value = {'selection_split': 'val', 'test_used_for_selection': False, 'candidates': candidates, 'selected': best,
        'native_screen_confidence': config()['native_training_validation_confidence'], 'final_AP_confidence': config()['ap_confidence']}
    path = folder() / 'FP32_selection.json'
    if path.exists() and read(path) != value:
        raise ValueError('Validation-selected FP32 source changed')
    save(path, value)
    # Reevaluate the selected artifact at its final path with the same evaluator.
    assess(target, 'val', target.parent / 'val.json')
    return value


if __name__ == '__main__':
    run()
