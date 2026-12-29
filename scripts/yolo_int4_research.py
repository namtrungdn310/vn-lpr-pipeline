"""Queued validation-only INT4 repair; baseline experiment stays immutable.

Run after the current five-pass baseline suite, then select using validation,
and only then evaluate the qualified candidate on test. No training or relabeling.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import time

from scripts.detection_paper.common import (
    ROOT, config as base_config, folder as base_folder, read, save, sha, signature,
    validate as validate_base, memory,
)

POLICY = ROOT / 'configs/detection/int4_research.json'


def config():
    return read(POLICY)


def folder():
    path = base_folder() / config()['output_subdirectory']; path.mkdir(parents=True, exist_ok=True)
    return path


def state(phase, done=0, total=0, **extra):
    save(folder() / 'state.json', {'phase': phase, 'status': 'running', 'pid': os.getpid(),
        'completed': done, 'total': total, 'progress_percent': round(100 * done / total, 2) if total else 0.,
        'updated': time.time(), **extra})


def freeze():
    import shutil
    from ocr.adaptation.benchmark import environment
    from scripts.paper_release.benchmark import validate_selection
    validate_base()
    validate_selection(ROOT / base_config()['ocr_release'], read(base_folder() / 'selected_registry.json'))
    value = {'policy': config(), 'policy_sha256': sha(POLICY), 'code_sha256': sha(__file__),
        'selftest_code_sha256': sha(ROOT / 'tests/detection/test_yolo_int4_research.py'),
        'baseline_execution_sha256': sha(base_folder() / 'execution_manifest.json'),
        'baseline_handoff_sha256': sha(base_folder() / 'handoff.json'),
        'baseline_validation_sha256': sha(base_folder() / 'ap/val/fp32.json'),
        'selected_ocr_sha256': sha(base_folder() / 'selected_registry.json'),
        'dataset_sha256': sha(base_folder() / 'full_scene/dataset.json'), 'test_used_for_selection': False,
        'environment': environment()}
    path = folder() / 'manifest.json'
    if path.exists():
        if read(path) != value:
            raise ValueError('INT4 research code/policy/inputs changed; preserve the old study')
    else:
        save(path, value)
        shutil.copy2(__file__, folder() / 'source_snapshot.py')
        shutil.copy2(POLICY, folder() / 'policy_snapshot.json')
    return value


def module_number(name):
    match = re.match(r'^/model\.(\d+)(?:/|$)', name)
    return int(match.group(1)) if match else None


def rewrite_scoped(source, target, last_module):
    """Exact Conv1x1 -> NHWC MatMul algebra, restricted before rewriting.

    Preserved head convolutions remain Conv, not slower FP32 transpose/MatMul
    replacements. Never rely on nodes_to_include as an ORT whitelist: ORT 1.20.1
    ORs it with op_types_to_quantize. Use explicit exclusion for all other MatMuls.
    """
    import onnx
    from onnx import helper, numpy_helper
    model = onnx.load(source); weights = {w.name: numpy_helper.to_array(w) for w in model.graph.initializer}
    nodes, added, converted = [], [], []
    for i, node in enumerate(model.graph.node):
        module = module_number(node.name)
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        w = weights.get(node.input[1]) if node.op_type == 'Conv' else None
        eligible = (module is not None and module <= last_module and w is not None
            and w.ndim == 4 and w.shape[2:] == (1, 1) and attrs.get('group', 1) == 1
            and attrs.get('strides', [1, 1]) == [1, 1] and not any(attrs.get('pads', [0, 0, 0, 0]))
            and attrs.get('auto_pad', b'NOTSET') in (b'NOTSET', b'VALID'))
        if not eligible:
            nodes.append(deepcopy(node)); continue
        prefix = f'protected_int4_{i}'; nhwc = prefix + '_nhwc'; weight = prefix + '_w'; mm = prefix + '_mm'
        added.append(numpy_helper.from_array(w[:, :, 0, 0].T.copy(), weight))
        nodes.append(helper.make_node('Transpose', [node.input[0]], [nhwc], name=prefix + '_in', perm=[0, 2, 3, 1]))
        nodes.append(helper.make_node('MatMul', [nhwc, weight], [mm], name=prefix))
        output = mm
        if len(node.input) > 2 and node.input[2]:
            bias = prefix + '_bias'; added.append(numpy_helper.from_array(weights[node.input[2]].copy(), bias))
            output = prefix + '_biased'; nodes.append(helper.make_node('Add', [mm, bias], [output], name=prefix + '_add'))
        nodes.append(helper.make_node('Transpose', [output], list(node.output), name=prefix + '_out', perm=[0, 3, 1, 2]))
        converted.append({'source_conv': node.name, 'matmul': prefix, 'module': module, 'weight_elements': int(w.size)})
    if not converted:
        raise ValueError('No eligible convolution inside the requested scope')
    used = {x for n in nodes for x in n.input} | {o.name for o in model.graph.output}
    retained = [deepcopy(w) for w in model.graph.initializer if w.name in used]
    del model.graph.node[:]; model.graph.node.extend(nodes)
    del model.graph.initializer[:]; model.graph.initializer.extend(retained + added)
    del model.graph.value_info[:]
    onnx.checker.check_model(model); onnx.save(model, target)
    return converted


def quantize_scoped(rewritten, target, converted, block):
    import onnx
    from onnxruntime.quantization.matmul_4bits_quantizer import DefaultWeightOnlyQuantConfig, MatMul4BitsQuantizer
    model = onnx.load(rewritten); allowed = {r['matmul'] for r in converted}
    excluded = [n.name for n in model.graph.node if n.op_type == 'MatMul' and n.name not in allowed]
    cfg = DefaultWeightOnlyQuantConfig(block_size=block, is_symmetric=True, accuracy_level=0, op_types_to_quantize=('MatMul',))
    quantizer = MatMul4BitsQuantizer(model, nodes_to_exclude=excluded, algo_config=cfg)
    quantizer.process(); quantizer.model.save_model_to_file(str(target), use_external_data_format=False)
    graph = onnx.load(target); onnx.checker.check_model(graph)
    actual = [n for n in graph.graph.node if n.op_type == 'MatMulNBits']
    if len(actual) != len(allowed):
        raise ValueError('Quantized MatMul count differs from declared scope')
    return {'sha256': sha(target), 'bytes': Path(target).stat().st_size, 'MatMulNBits': len(actual),
        'ops': dict(Counter(n.op_type for n in graph.graph.node)), 'excluded_matmuls': excluded}


def qualified(scores, baseline):
    cfg = config()
    return (scores['AP']['AP50_95'] >= baseline['AP']['AP50_95'] - cfg['max_AP50_95_loss_pp']
        and scores['operating']['Recall'] >= baseline['operating']['Recall'] - cfg['max_operating_recall_loss_pp'])


def choose(candidates, baseline):
    accepted = [r for r in candidates if qualified(r['validation'], baseline)]
    return min(accepted, key=lambda r: (r['graph']['bytes'], -r['validation']['AP']['AP50_95'],
        -r['validation']['operating']['Recall'])) if accepted else None


def setup():
    import cv2
    import psutil
    from ocr.cpu_protocol import apply
    freeze(); memory(6); context = apply(); cv2.setNumThreads(1)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    return context


def make_detector(path, ap=False):
    from plate_detection.runtime import PlateDetector
    cfg = base_config()
    return PlateDetector(path, size=640, confidence=cfg['ap_confidence'] if ap else cfg['confidence'],
        max_det=cfg['ap_max_det'] if ap else cfg['operating_max_det'], threads=cfg['threads'])


def rows_for(split):
    return [r for r in read(base_folder() / 'full_scene/dataset.json')['rows'] if r['split'] == split]


def image(row):
    from plate_detection.data import read_image
    if sha(row['path']) != row['image_sha256']:
        raise ValueError('Source image changed')
    return read_image(row['path'])


def evaluate_ap(path, split, output, label):
    from scripts.detection_paper.metrics import aabb_quad, envelope, average_precision, operating
    cfg = base_config(); expected = {'model_sha256': sha(path), 'manifest_sha256': sha(folder() / 'manifest.json'), 'split': split}
    if output.exists():
        result = read(output)
        if result['provenance'] != expected:
            raise ValueError('Accuracy receipt mismatch')
        return result
    partial = output.with_suffix('.partial.json')
    ledger = read(partial) if partial.exists() else {'provenance': expected, 'records': {}}
    if ledger['provenance'] != expected:
        raise ValueError('Partial AP receipt has different provenance')
    infer = make_detector(path, ap=True); rows = rows_for(split)
    for i, row in enumerate(rows, 1):
        if row['id'] not in ledger['records']:
            predicted = infer(image(row))
            ledger['records'][row['id']] = {'id': row['id'], 'image_sha256': row['image_sha256'],
                'gt': [aabb_quad(g['bbox']) for g in row['plates']],
                'predictions': [{**p, 'oriented_quad': p['quad'], 'quad': envelope(p['quad'])} for p in predicted]}
        if i % 16 == 0 or i == len(rows):
            memory(); save(partial, ledger); state('AABB_validation' if split == 'val' else 'selected_AABB_test', i, len(rows), model=label)
    records = [ledger['records'][r['id']] for r in rows]
    result = {'provenance': expected, 'records': records, 'AP': average_precision(records),
        'operating': operating(records, cfg['confidence'], cfg['operating_max_det'], cfg['match_iou']),
        'geometry': 'Predicted OBB envelope versus source AABB; NOT OBB mAP'}
    save(output, result); return result


def prepare_candidate(candidate):
    import numpy as np
    import onnx
    from scripts.detection_paper.common import model_path
    from plate_detection.runtime import letterbox
    from plate_detection.train import compare_outputs
    source = model_path('fp32'); dest = folder() / 'candidates' / candidate['name']; dest.mkdir(parents=True, exist_ok=True)
    done = dest / 'prepared.json'
    if done.exists():
        previous = read(done)
        if previous['candidate'] != candidate or previous['graph']['sha256'] != sha(dest / 'model.onnx'):
            raise ValueError('Candidate changed')
        return previous
    rewritten = dest / 'scoped_fp32.onnx'
    converted = rewrite_scoped(source, rewritten, candidate['last_quantized_module'])
    original = make_detector(source); transformed = make_detector(rewritten); checks = []
    for row in rows_for('val')[:8]:
        tensor = letterbox(image(row), 640)[0]
        a = original.engine.run(None, {original.input: tensor})[0]
        b = transformed.engine.run(None, {transformed.input: tensor})[0]
        count, error = compare_outputs(a, b, base_config()['confidence'])
        checks.append({'id': row['id'], 'selected_boxes': count, 'max_score_error': error})
    if not sum(c['selected_boxes'] for c in checks):
        raise ValueError('FP32 algebra check has no detectable validation object')
    del original, transformed
    graph = quantize_scoped(rewritten, dest / 'model.onnx', converted, candidate['block_size'])
    original_head = {n.name for n in onnx.load(source).graph.node if n.op_type == 'Conv' and module_number(n.name) == config()['protected_module']}
    actual_head = {n.name for n in onnx.load(dest / 'model.onnx').graph.node if n.op_type == 'Conv' and module_number(n.name) == config()['protected_module']}
    if not original_head or actual_head != original_head:
        raise ValueError('Detection head convolutions were changed unexpectedly')
    result = {'candidate': candidate, 'graph': graph, 'converted': converted, 'FP32_algebra_checks': checks,
        'head_convolutions_preserved': len(original_head), 'activation_calibration_used': False, 'selection_split': 'val'}
    save(done, result); return result


def timing_worker(task, index):
    from scripts.detection_paper.common import model_path
    from scripts.paper_release.common import pipeline
    from plate_detection.runtime import crop_plate
    from ocr.metrics import normalize
    from ocr.cpu_protocol import check
    from scripts.vietlpr_paper_benchmark import quiet_power
    context = setup(); cfg = base_config(); selected = read(folder() / 'selection.json')['selected']
    path = model_path('fp32') if task.endswith('fp32') else Path(selected['path'])
    if not task.endswith('fp32') and sha(path) != selected['graph']['sha256']:
        raise ValueError('Selected INT4 file changed')
    det = make_detector(path)
    if task.startswith('full_'):
        spec = read(base_folder() / 'selected_registry.json')['VietLPR_v1']; ocr = pipeline(spec, cfg['threads'])
        def infer(pixels):
            outputs = []
            for p in det(pixels):
                crop, _ = crop_plate(pixels, p['quad'], cfg['crop_padding'])
                outputs.append({**p, 'text': normalize(ocr(crop)['text'])})
            return outputs
    else:
        infer = det
    rows = rows_for('test'); pixels = [image(r) for r in rows]; warm = image(rows_for('val')[0]); memory()
    power = quiet_power()
    if power['ac'] is False:
        raise ValueError('CPU timing requires AC')
    for _ in range(cfg['warmup']):
        infer(warm)
    order = list(range(len(rows))); random.Random(cfg['seed'] + index).shuffle(order)
    values = [None] * len(rows)
    for step, i in enumerate(order, 1):
        begin = time.perf_counter_ns(); predicted = infer(pixels[i]); elapsed = (time.perf_counter_ns() - begin) / 1e6
        values[i] = {'id': rows[i]['id'], 'image_sha256': rows[i]['image_sha256'], 'predictions': predicted, 'time_ms': elapsed}
        if step % 16 == 0 or step == len(rows):
            memory(); state('paired_CPU_benchmark', step, len(rows), model=task, round=index + 1,
                model_progress_percent=round(100 * (index * len(rows) + step) / (cfg['rounds'] * len(rows)), 2))
    check(context)
    if power != quiet_power():
        raise ValueError('Power state changed during timing')
    save(folder() / 'passes' / task / f'round_{index+1}.json', {'task': task, 'round': index + 1, 'cpu': context,
        'power': power, 'manifest_sha256': sha(folder() / 'manifest.json'),
        'selection_sha256': sha(folder() / 'selection.json'), 'model_sha256': sha(path), 'records': values})


def collect():
    from scripts.detection_paper.metrics import text_scores, aabb_quad, envelope
    cfg = base_config(); results = []; rows = rows_for('test')
    expected_models = {'fp32': cfg['model_hashes']['fp32'], 'int4': read(folder() / 'selection.json')['selected']['graph']['sha256']}
    for task in ['detector_fp32', 'detector_int4', 'full_fp32', 'full_int4']:
        paths = [folder() / 'passes' / task / f'round_{i+1}.json' for i in range(config()['independent_process_rounds'])]
        if not all(p.exists() for p in paths):
            continue
        values = [read(p) for p in paths]; first = values[0]['records']
        expected = [(r['id'], r['image_sha256']) for r in rows]
        for index, v in enumerate(values):
            if v['task'] != task or v['round'] != index + 1 or v['manifest_sha256'] != sha(folder() / 'manifest.json') or v['selection_sha256'] != sha(folder() / 'selection.json'):
                raise ValueError('Timing provenance changed')
            if v['model_sha256'] != expected_models[task.rsplit('_', 1)[1]] or v['cpu'] != values[0]['cpu'] or v['power'] != values[0]['power']:
                raise ValueError('Timing model, CPU or power settings differ')
            if [(r['id'], r['image_sha256']) for r in v['records']] != expected:
                raise ValueError('Timing test images changed')
            if [r['predictions'] for r in v['records']] != [r['predictions'] for r in first]:
                raise ValueError('Repeated predictions differ')
            if any(not math.isfinite(r['time_ms']) or r['time_ms'] <= 0 for r in v['records']):
                raise ValueError('Invalid timing')
        means = [statistics.mean(r['time_ms'] for r in v['records']) for v in values]
        speed = statistics.mean(means)
        result = {'task': task, 'Speed': speed, 'Speed_std': statistics.stdev(means), 'FPS': 1000 / speed, 'round_mean_ms': means}
        if task.startswith('full_'):
            result.update(text_scores([{'plates': [{'quad': aabb_quad(g['bbox']), 'text': g['text']} for g in row['plates']],
                'predictions': [{**p, 'quad': envelope(p['quad'])} for p in v['predictions']]}
                for row, v in zip(rows, first, strict=True)], cfg['match_iou']))
        results.append(result)
    save(folder() / 'results.json', results); return results


def table():
    dest = folder(); path = dest / 'selection.json'
    if not path.exists():
        p = read(dest / 'state.json') if (dest / 'state.json').exists() else {}
        return '**Kiểm tra INT4:** ' + p.get('phase', 'chưa khởi động') + '. Cấu hình chỉ được chọn từ validation; bảng OBB vẫn chờ dữ liệu gốc.\n'
    value = read(path); baseline = value['baseline_validation']
    lines = ['**INT4 bảo vệ head — chọn bằng validation, đối chiếu AABB nguồn.**\n',
        '| Cấu hình | AP50 (%) | AP50–95 (%) | Recall (%) | MB | W4 ops | Qua ngưỡng |',
        '|---|---:|---:|---:|---:|---:|---|',
        f"| FP32 | {baseline['AP']['AP50']:.4f} | {baseline['AP']['AP50_95']:.4f} | {baseline['operating']['Recall']:.4f} | {value['fp32_bytes']/1e6:.3f} | 0 | Chuẩn |"]
    for c in value['candidates']:
        v = c['validation']; graph = c['graph']
        lines.append(f"| {c['name']} | {v['AP']['AP50']:.4f} | {v['AP']['AP50_95']:.4f} | {v['operating']['Recall']:.4f} | {graph['bytes']/1e6:.3f} | {graph['MatMulNBits']} | {c['qualified']} |")
    chosen = value['selected']
    lines.append('\nĐã chọn: ' + (chosen['name'] if chosen else 'Không có cấu hình đạt ngưỡng; giữ kết quả loại, không công bố thành bản đạt chất lượng.'))
    path = dest / 'results.json'
    results = read(path) if path.exists() else []
    if results:
        lines += ['\n**Đo cùng đợt, năm process/vòng độc lập; full = YOLO → crop → VietLPR_v1 FP32.**\n',
            '| Pipeline | ACC (%) | CER (%) | ms/cảnh ± SD | FPS |', '|---|---:|---:|---:|---:|']
        for r in results:
            acc = f"{r['ACC']:.4f}" if 'ACC' in r else '—'; cer = f"{r['CER']:.4f}" if 'CER' in r else '—'
            lines.append(f"| {r['task']} | {acc} | {cer} | {r['Speed']:.3f} ± {r['Speed_std']:.3f} | {r['FPS']:.2f} |")
    lines.append('\nW4 chỉ ở trọng số pointwise Conv thuộc phạm vi ghi rõ; head và activation FP32. Không phải mAP OBB, không phải toàn mạng INT4, không phải fine-tune. Bản INT4 cũ và hồ sơ benchmark ban đầu được giữ riêng.')
    return '\n'.join(lines) + '\n'


def publish():
    text = table(); (folder() / 'comparison.md').write_text(text, encoding='utf-8')
    for name in ['07_quantize_yolo26_obb.ipynb', '13_evaluate_detector_full_pipeline.ipynb']:
        path = ROOT / 'notebooks' / name
        book = read(path)
        for c in book['cells']:
            if c.get('metadata', {}).get('yolo_int4_research_table'):
                c['execution_count'] = None
                c['outputs'] = [{'output_type': 'display_data', 'data': {'text/markdown': text, 'text/plain': text}, 'metadata': {}}]
        path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def child(*args):
    from scripts.paper_release.common import child as hidden_child
    command = [str(ROOT / '.venv-benchmark/Scripts/python.exe'), '-u', '-B', '-m', 'scripts.yolo_int4_research', *map(str, args)]
    log = folder() / 'research.log'
    for attempt in range(12):
        while True:
            try:
                memory(6); break
            except RuntimeError as error:
                state('waiting_memory', status='waiting_memory', error=str(error)); time.sleep(15)
        begin = log.stat().st_size if log.exists() else 0
        code = hidden_child(command, log, env={'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        if code == 0:
            return
        with log.open('rb') as stream:
            stream.seek(begin); error = stream.read().decode('utf-8', errors='replace')
        if 'Paused before memory exhaustion' not in error or attempt == 11:
            raise RuntimeError('INT4 child failed; see ' + str(log) + '\n' + error[-2000:])
        state('memory_recovery', status='waiting_memory'); time.sleep(15)


def run():
    from ocr.paddle_suite_state import model_lock
    from scripts.detection_paper.common import model_path
    dest = folder()
    with model_lock(dest / 'controller'):
        try:
            if (dest / 'complete.json').exists():
                freeze(); return read(dest / 'complete.json')
            while not (base_folder() / 'handoff.json').exists():
                p = read(base_folder() / 'state.json') if (base_folder() / 'state.json').exists() else {}
                if p.get('status') == 'needs_attention':
                    raise RuntimeError('Baseline requires attention; INT4 research will not compete with or restart it blindly')
                state('queued_after_baseline_benchmark', status='queued'); time.sleep(15)
            state('freeze_INT4_study'); freeze()
            child('selftest')
            for c in config()['candidates']:
                child('candidate', '--name', c['name'])
            baseline = read(base_folder() / 'ap/val/fp32.json'); candidates = []
            for c in config()['candidates']:
                d = dest / 'candidates' / c['name']; graph = read(d / 'prepared.json')['graph']; v = read(d / 'val.json')
                candidates.append({'name': c['name'], 'candidate': c, 'path': str(d / 'model.onnx'), 'graph': graph,
                    'validation': {'AP': v['AP'], 'operating': v['operating']}, 'qualified': qualified(v, baseline)})
            selected = choose(candidates, baseline)
            selection = {'selection_split': 'val', 'test_used_for_selection': False, 'manifest_sha256': sha(dest / 'manifest.json'),
                'baseline_validation': {'AP': baseline['AP'], 'operating': baseline['operating']},
                'fp32_bytes': model_path('fp32').stat().st_size, 'candidates': candidates, 'selected': selected}
            if (dest / 'selection.json').exists() and read(dest / 'selection.json') != selection:
                raise ValueError('Validation selection changed after freeze')
            save(dest / 'selection.json', selection); publish()
            if selected:
                child('selected-test')
                for i in range(config()['independent_process_rounds']):
                    tasks = ['detector_fp32', 'detector_int4', 'full_fp32', 'full_int4']; random.Random(base_config()['seed'] + i).shuffle(tasks)
                    for task in tasks:
                        if not (dest / 'passes' / task / f'round_{i+1}.json').exists():
                            child('timing', '--name', task, '--round', i)
                        collect(); publish()
            validate_base(); publish()
            completed = {'status': 'complete' if selected else 'complete_no_qualified_candidate',
                'selected': selected['name'] if selected else None, 'test_used_for_selection': False,
                'training_performed': False, 'OBB_source_still_required': True, 'manifest_sha256': sha(dest / 'manifest.json')}
            save(dest / 'complete.json', completed); state(completed['status'], 1, 1, status=completed['status'])
            return completed
        except BaseException as error:
            import traceback
            save(dest / 'failure.json', {'error': repr(error), 'traceback': traceback.format_exc(), 'updated': time.time()})
            state('needs_attention', status='needs_attention', error=repr(error)); raise


def start():
    import psutil
    from ocr.paddle_suite_state import model_lock
    from scripts.detection_paper.runner import start as baseline_start
    baseline_start(); dest = folder()
    with model_lock(dest / 'launch'):
        if (dest / 'complete.json').exists():
            return read(dest / 'complete.json')
        path = dest / 'process.json'
        if path.exists():
            previous = read(path)
            try:
                p = psutil.Process(previous['pid'])
                if abs(p.create_time() - previous['create_time']) < .1 and 'scripts.yolo_int4_research' in p.cmdline():
                    return previous
            except psutil.NoSuchProcess:
                pass
        with (dest / 'research.log').open('ab') as stream:
            p = subprocess.Popen([str(ROOT / '.venv-benchmark/Scripts/python.exe'), '-u', '-B', '-m',
                'scripts.yolo_int4_research', 'run'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        result = {'pid': p.pid, 'create_time': psutil.Process(p.pid).create_time(), 'folder': str(dest)}
        save(path, result); return result


def monitor():
    import html
    from IPython.display import display, HTML, Markdown
    from scripts.detection_paper.report import tables
    view = display(HTML('Đang đọc tiến độ…'), display_id=True)
    try:
        while True:
            baseline = read(base_folder() / 'state.json') if (base_folder() / 'state.json').exists() else {}
            own = read(folder() / 'state.json') if (folder() / 'state.json').exists() else {}
            p = baseline if not (base_folder() / 'handoff.json').exists() else own
            percent = p.get('model_progress_percent', p.get('progress_percent', 0.))
            text = f"{p.get('model','')} · {p.get('phase','')} · {percent:.2f}%"
            view.update(HTML('<b>' + html.escape(text) + '</b>'))
            if p.get('status') in ['needs_attention', 'complete', 'complete_no_qualified_candidate']:
                if p.get('error'):
                    print(p['error'])
                break
            time.sleep(3)
    except KeyboardInterrupt:
        print('Đã dừng màn hình; tiến trình nền vẫn tiếp tục.')
    display(Markdown(tables())); display(Markdown(table()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['start', 'run', 'candidate', 'timing', 'selected-test', 'selftest'])
    parser.add_argument('--name'); parser.add_argument('--round', type=int, default=0); args = parser.parse_args()
    if args.action == 'start':
        print(json.dumps(start()))
    elif args.action == 'run':
        run()
    elif args.action == 'selftest':
        setup()
        import unittest
        suite = unittest.defaultTestLoader.loadTestsFromName('tests.detection.test_yolo_int4_research')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)
        save(folder() / 'selftest.json', {'status': 'passed', 'tests': result.testsRun})
    elif args.action == 'candidate':
        setup(); candidate = next(c for c in config()['candidates'] if c['name'] == args.name)
        result = prepare_candidate(candidate)
        evaluate_ap(folder() / 'candidates' / args.name / 'model.onnx', 'val', folder() / 'candidates' / args.name / 'val.json', args.name)
    elif args.action == 'selected-test':
        setup(); selected = read(folder() / 'selection.json')['selected']
        if selected is None or sha(selected['path']) != selected['graph']['sha256']:
            raise ValueError('No validation-qualified unchanged candidate')
        evaluate_ap(Path(selected['path']), 'test', folder() / 'selected_test.json', selected['name'])
    else:
        timing_worker(args.name, args.round)
