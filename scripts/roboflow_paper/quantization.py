"""Fresh train-only W8A8 calibration and genuine W4A32 pointwise weights."""
from collections import Counter
from pathlib import Path
import random
import shutil

from .common import ROOT, config, folder, read, save, sha, state, memory, cpu


def calibration():
    cfg = config(); rows = [r for r in read(folder() / 'dataset.json')['rows'] if r['split'] == 'train']
    random.Random(cfg['seed']).shuffle(rows); rows = rows[:cfg['calibration_images']]
    if len(rows) != cfg['calibration_images'] or any(r['split'] != 'train' for r in rows):
        raise ValueError('Calibration must contain only the fixed train split')
    value = {'split': 'train', 'rows': rows, 'seed': cfg['seed'], 'samples': len(rows),
        'dataset_sha256': sha(folder() / 'dataset.json'), 'preprocess': 'letterbox 640, pad114, BGR->RGB, NCHW float32/255'}
    path = folder() / 'calibration.json'
    if path.exists() and read(path) != value:
        raise ValueError('Calibration selection changed')
    save(path, value); return rows


def int8(source, target, rows, spec):
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from plate_detection.runtime import letterbox
    from plate_detection.data import read_image
    from scripts.yolo_int4_research import module_number
    graph = onnx.load(source); key = graph.graph.input[0].name
    excluded = []
    for node in graph.graph.node:
        if node.op_type != 'Conv':
            continue
        index = module_number(node.name)
        if index is None or index == 23 or (spec['exclude'] == 'neck_head' and index > 10):
            excluded.append(node.name)
    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rows = iter(rows); self.done = 0
        def get_next(self):
            row = next(self.rows, None)
            if row is None:
                return None
            if row['split'] != 'train' or sha(row['path']) != row['image_sha256']:
                raise ValueError('Calibration source changed')
            self.done += 1
            if self.done % 16 == 0:
                memory(); state('train_only_INT8_calibration', self.done, len(rows), model=spec['name'])
            return {key: letterbox(read_image(row['path']), 640)[0]}
    quantize_static(str(source), str(target), Reader(), quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
        op_types_to_quantize=['Conv'], nodes_to_exclude=excluded, calibrate_method=CalibrationMethod.MinMax,
        extra_options={'ActivationSymmetric': False, 'WeightSymmetric': True, 'CalibTensorRangeSymmetric': False,
            'DedicatedQDQPair': False, 'CalibMaxIntermediateOutputs': 4})
    onnx.checker.check_model(str(target))
    return {'excluded_Conv_nodes': excluded, 'activation_type': 'uint8', 'weight_type': 'int8',
        'calibration_train_images': len(rows), 'calibration_sha256': sha(folder() / 'calibration.json')}


def prepare(name):
    import onnx
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from scripts.yolo_int4_research import rewrite_scoped, quantize_scoped
    from plate_detection.runtime import letterbox
    from plate_detection.data import read_image
    from plate_detection.train import compare_outputs
    from .evaluate import assess, val_speed, detector
    cpu(); memory(6); cfg = config(); all_specs = cfg['int8_candidates'] + cfg['int4_candidates']
    spec = next(s for s in all_specs if s['name'] == name)
    dest = folder() / 'candidates' / name; dest.mkdir(parents=True, exist_ok=True)
    source = folder() / 'models/fp32/model.onnx'; target = dest / 'model.onnx'
    proof = dest / 'prepared.json'
    if proof.exists():
        previous = read(proof)
        if previous['source_sha256'] != sha(source) or previous['graph']['sha256'] != sha(target) or previous['spec'] != spec:
            raise ValueError('Quantized candidate changed')
    else:
        state('build_quantized_graph', model=name)
        if name.startswith('int8'):
            pre = folder() / 'models/fp32/preprocessed.onnx'
            if not pre.exists():
                quant_pre_process(source, pre, skip_optimization=True, skip_symbolic_shape=True)
            details = int8(pre, target, calibration(), spec)
            scope = 'W8A8 uint8/int8 QDQ on ' + ('backbone modules0-10' if spec['exclude'] == 'neck_head' else 'backbone+neck modules0-22') + '; detector head and other ops FP32'
        else:
            rewritten = dest / 'scoped_fp32.onnx'; converted = rewrite_scoped(source, rewritten, spec['last_quantized_module'])
            original, other = detector(source), detector(rewritten); checks = []
            for row in [r for r in read(folder() / 'dataset.json')['rows'] if r['split'] == 'val'][:8]:
                x = letterbox(read_image(row['path']), 640)[0]
                a = original.engine.run(None, {original.input: x})[0]; b = other.engine.run(None, {other.input: x})[0]
                count, error = compare_outputs(a, b, cfg['confidence'])
                checks.append({'id': row['id'], 'matched': count, 'max_score_error': error})
            del original, other
            if not sum(c['matched'] for c in checks):
                raise ValueError('No actual object in FP32 algebra parity check')
            details = {'converted': converted, 'algebra_checks': checks,
                'packing': quantize_scoped(rewritten, target, converted, spec['block_size']), 'activation_calibration': False}
            scope = f"W4A32 on eligible pointwise Conv in modules0-{spec['last_quantized_module']}, block{spec['block_size']}; remaining Conv, detector head, activations FP32"
        graph = onnx.load(target); counts = dict(Counter(n.op_type for n in graph.graph.node))
        if name.startswith('int8') and (not counts.get('QuantizeLinear') or not counts.get('DequantizeLinear')):
            raise ValueError('INT8 candidate is not a genuine quantized graph')
        if name.startswith('int4') and not counts.get('MatMulNBits'):
            raise ValueError('INT4 candidate has no packed 4-bit operation')
        graph_info = {'sha256': sha(target), 'bytes': target.stat().st_size, 'ops': counts}
        save(proof, {'spec': spec, 'scope': scope, 'source_sha256': sha(source), 'graph': graph_info, 'details': details,
            'selection_split': 'val', 'test_used': False})
    val = assess(target, 'val', dest / 'val.json'); speed = val_speed(target, dest / 'speed.json')
    return {'prepared': read(proof), 'validation': val, 'validation_latency': speed}


def qualified(scores, baseline):
    cfg = config()
    return (scores['AP']['AP50_95'] >= baseline['AP']['AP50_95'] - cfg['quantization_max_AP_loss_pp']
        and scores['operating']['Recall'] >= baseline['operating']['Recall'] - cfg['quantization_max_recall_loss_pp'])


def select():
    cfg = config(); base = read(folder() / 'models/fp32/val.json'); source = folder() / 'models/fp32/model.onnx'
    chosen = {'fp32': {'path': str(source), 'sha256': sha(source), 'scope': 'Original exported YOLO26n-OBB FP32', 'quality_gate': True,
        'validation_AP50_95': base['AP']['AP50_95'], 'validation_recall': base['operating']['Recall']}}
    trials = []
    for precision, specs in [('int8', cfg['int8_candidates']), ('int4', cfg['int4_candidates'])]:
        candidates = []
        for spec in specs:
            dest = folder() / 'candidates' / spec['name']; p = read(dest / 'prepared.json'); val = read(dest / 'val.json'); speed = read(dest / 'speed.json')
            if sha(dest / 'model.onnx') != p['graph']['sha256'] or val['protocol']['model_sha256'] != p['graph']['sha256']:
                raise ValueError('Candidate selection receipt mismatch')
            eligible = qualified(val, base)
            row = {'name': spec['name'], 'precision': precision, 'path': str(dest / 'model.onnx'), 'sha256': p['graph']['sha256'],
                'scope': p['scope'], 'quality_gate': eligible, 'val_AP50': val['AP']['AP50'], 'val_AP50_95': val['AP']['AP50_95'],
                'val_recall': val['operating']['Recall'], 'val_mean_ms': speed['mean_ms'], 'bytes': p['graph']['bytes']}
            candidates.append(row); trials.append(row)
        eligible = [c for c in candidates if c['quality_gate']]
        if eligible:
            best = min(eligible, key=lambda c: (c['val_mean_ms'], -c['val_AP50_95'], c['bytes']))
        else:
            # Keep a transparently failed row for the requested three-precision
            # comparison; do not disguise it as an accepted deployment candidate.
            best = max(candidates, key=lambda c: (c['val_AP50_95'], c['val_recall'], -c['val_mean_ms']))
        target = folder() / 'models' / precision / 'model.onnx'; target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(target) != best['sha256']:
            raise ValueError('Selected quantization changed after freeze')
        if not target.exists():
            shutil.copy2(best['path'], target)
        chosen[precision] = {**best, 'path': str(target)}
    selection = {'selection_split': 'val', 'test_used_for_selection': False, 'trials': trials, 'selected': chosen}
    path = folder() / 'quantization_selection.json'
    if path.exists() and read(path) != selection:
        raise ValueError('Quantization validation selection changed')
    save(path, selection); save(folder() / 'selected_models.json', chosen); return chosen


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('name'); args = parser.parse_args(); prepare(args.name)
