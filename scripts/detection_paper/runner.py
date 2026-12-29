"""One hidden controller: source recovery, validation, locked controls, full timing."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import time

from .common import ROOT, config, folder, read, save, sha, state, freeze, validate


def child(*args):
    command = [str(ROOT / '.venv-benchmark/Scripts/python.exe'), '-u', '-B', '-m', 'scripts.detection_paper.evaluate', *map(str, args)]
    log = folder() / 'evaluation.log'
    # Do not retry deterministic geometry/model errors indefinitely.
    # Memory pressure can be retried from saved receipts without a new notebook action.
    for attempt in range(1, 13):
        from .common import memory
        while True:
            try:
                memory(config()['memory_start_min_gib']); break
            except RuntimeError as error:
                state('waiting_for_memory', status='waiting_memory', error=str(error)); time.sleep(15)
        with log.open('ab') as stream:
            start = log.stat().st_size
            proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
            code = proc.wait()
        if code == 0:
            return
        with log.open('rb') as stream:
            stream.seek(start); output = stream.read().decode('utf-8', errors='replace')
        if 'Paused before memory exhaustion' not in output or attempt == 12:
            raise RuntimeError('Evaluation child failed; see ' + str(log) + '\n' + output[-3000:])
        state('memory_recovery', status='waiting_memory', attempt=attempt); time.sleep(15)


def validation_decision():
    cfg = config(); dest = folder(); fp = read(dest / 'ap/val/fp32.json'); op = fp['operating']
    target_met = op['Recall'] >= cfg['domain_validation_recall_target_percent']
    decision = {'selection_split': 'val', 'test_used': False, 'FP32_AABB_scores': {'AP': fp['AP'], 'operating': op},
        'AABB_recall_screen_target_percent': cfg['domain_validation_recall_target_percent'],
        'screen_passed': target_met,
        'decision': 'retain_frozen_detector_for_controls' if target_met else 'domain_finetuning_indicated_pending_real_OBB_labels',
        'training_allowed': False,
        'reason_training_not_started': 'VNLP source boxes are axis-aligned; no genuine oriented whole-plate training labels were supplied.',
        'rotation_quality_established': False, 'test_may_select_variant': False,
        'ROBOfLOW_restore_required': True, 'weights_will_not_be_overwritten': True}
    gate = {}
    for kind in ['int8', 'int4']:
        q = read(dest / 'ap/val' / (kind + '.json'))
        gate[kind] = {'AP50_95_delta_pp': q['AP']['AP50_95'] - fp['AP']['AP50_95'],
            'recall_delta_pp': q['operating']['Recall'] - op['Recall'],
            'within_1pp_AP_and_recall': q['AP']['AP50_95'] >= fp['AP']['AP50_95'] - 1 and q['operating']['Recall'] >= op['Recall'] - 1,
            'interpretation': 'quality diagnostic on source AABB, not an OBB qualification'}
    decision['quantization_validation'] = gate
    save(dest / 'validation_decision.json', decision)
    return decision


def review_requirements():
    dest = folder(); cfg = config()
    raw = ROOT / 'Vietnamese-License-Plate-1'
    save(dest / 'source_restore_requirements.json', {
        'roboflow': {'source_url': 'https://universe.roboflow.com/thaos-workspace-ciocz/vietnamese-license-plate-ypfnp',
            'version': 1, 'license': 'CC BY 4.0', 'status': 'source_not_available',
            'expected_image_counts': {'train': 3616, 'valid': 517, 'test': 258},
            'expected_built_counts': {'train': 3591, 'val': 515, 'test': 258},
            'local_expected_source': str(raw), 'source_found': (raw / 'data.yaml').exists(),
            'blocker': 'Public Universe download returned HTTP 403; API export returned HTTP 401; no configured credentials.',
            'required': 'Original version-1 ZIP or folder including full-scene images and polygon labels; preserve reviewed source-image SHA.'},
        'vnlp': {'source_restored_and_verified': True, 'source_geometry': 'axis-aligned whole-plate boxes',
            'OBB_training_allowed': False, 'required_for_OBB_finetune': 'Image-specific whole-plate oriented polygons, all plates included; retain OCR group splits.'},
        'pending_steps': ['Restore and audit original Roboflow polygons, including overlap with OCR train/val/test.',
            'Re-evaluate all three detector graphs using exact polygon IoU on that dataset.',
            'If validation requires adaptation, obtain true VNLP plate OBB labels and fine-tune in a new D: run.',
            'After any weight update, verify new FP32 export and rebuild quantization with train-only calibration and val-only selection.',
            'Re-run full-pipeline table for a new selected detector in a separate immutable study.']})
    target = dest / 'full_scene/whole_plate_obb_review.jsonl'
    if not target.exists():
        with target.open('w', encoding='utf-8') as stream:
            for r in read(dest / 'full_scene/dataset.json')['rows']:
                # Deliberately no invented OBB or machine-recognized text called GT.
                stream.write(json.dumps({'id': r['id'], 'image': r['path'], 'image_sha256': r['image_sha256'],
                    'split': r['split'], 'ocr_groups': r['ocr_groups'], 'reviewed': False,
                    'all_visible_plates_annotated': False, 'geometry_origin': '', 'reviewer': '',
                    'source_AABB_reference': r['plates'], 'whole_plate_polygons': []}, ensure_ascii=False) + '\n')


def run():
    from ocr.paddle_suite_state import model_lock
    from . import acquire, dataset, report
    from .evaluate import tasks, collect
    dest = folder()
    with model_lock(dest / 'controller'):
        if (dest / 'handoff.json').exists():
            validate(); return read(dest / 'handoff.json')
        try:
            state('restore_source'); acquire.run(); dataset.run(); review_requirements(); freeze()
            for kind in config()['model_hashes']:
                path = dest / 'ap/val' / (kind + '.json')
                if not path.exists():
                    child('ap', '--kind', kind, '--split', 'val')
                report.publish()
            validation_decision(); report.publish()
            # Existing, unchanged weights are measured as frozen controls even if
            # adaptation is indicated. Never label this as a successfully fine-tuned model.
            for kind in config()['model_hashes']:
                path = dest / 'ap/test' / (kind + '.json')
                if not path.exists():
                    child('ap', '--kind', kind, '--split', 'test')
                report.publish()
            for index in range(config()['rounds']):
                order = list(tasks()); random.Random(config()['seed'] + index).shuffle(order)
                for name in order:
                    path = dest / 'passes' / name / f'round_{index + 1}.json'
                    if not path.exists():
                        child('timing', '--name', name, '--round', index)
                    collect(); report.publish()
            collect(); report.handoff()
            state('diagnostics_complete_pending_OBB_source_and_geometry', 1, 1, status='needs_source_annotations')
        except BaseException as error:
            import traceback
            save(dest / 'failure.json', {'error': repr(error), 'traceback': traceback.format_exc(), 'updated': time.time()})
            state('needs_attention', status='needs_attention', error=repr(error)); raise


def start():
    import psutil
    from ocr.paddle_suite_state import model_lock
    dest = folder()
    with model_lock(dest / 'launch'):
        if (dest / 'handoff.json').exists():
            return {'status': read(dest / 'handoff.json')['status'], 'folder': str(dest)}
        path = dest / 'process.json'
        if path.exists():
            p = read(path)
            try:
                proc = psutil.Process(p['pid'])
                if abs(proc.create_time() - p['create_time']) < .1 and 'scripts.detection_paper.runner' in proc.cmdline():
                    return p
            except psutil.NoSuchProcess:
                pass
        with (dest / 'controller.log').open('ab') as log:
            proc = subprocess.Popen([str(ROOT / '.venv-benchmark/Scripts/python.exe'), '-u', '-B', '-m',
                'scripts.detection_paper.runner', 'run'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        result = {'pid': proc.pid, 'create_time': psutil.Process(proc.pid).create_time(), 'folder': str(dest)}
        save(path, result); return result


def monitor():
    import html
    from IPython.display import HTML, Markdown, display
    from .report import tables
    dest = folder(); handle = display(HTML('Đang đọc trạng thái detector/full pipeline…'), display_id=True)
    try:
        while True:
            path = dest / 'state.json'; p = read(path) if path.exists() else {'status': 'starting'}
            percent = p.get('model_progress_percent', p.get('progress_percent', 0))
            text = f"{p.get('model','')} · {p.get('phase','')} · model {percent:.2f}% · toàn bước {p.get('progress_percent',0):.2f}%"
            handle.update(HTML('<b>' + html.escape(text) + '</b>'))
            if p['status'] in ['needs_attention', 'needs_source_annotations']:
                if 'error' in p:
                    print(p['error'])
                break
            time.sleep(3)
    except KeyboardInterrupt:
        print('Đã dừng màn hình; tiến trình nền vẫn tiếp tục.')
    display(Markdown(tables()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['start', 'run', 'status'])
    args = parser.parse_args()
    if args.action == 'start':
        print(json.dumps(start()))
    elif args.action == 'run':
        run()
    else:
        print(json.dumps(read(folder() / 'state.json'), ensure_ascii=False, indent=2))
