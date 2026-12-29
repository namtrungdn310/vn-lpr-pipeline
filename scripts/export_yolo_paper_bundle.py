"""Local handoff package after measured results and reference AP checks finish."""
import json
from pathlib import Path
import shutil
import zipfile

from scripts.roboflow_paper.common import ROOT, config, folder, read, save, sha, validate


def run():
    validate(); dest = folder(); verification = read(dest / 'handoff.json')
    if verification['status'] != 'complete':
        raise ValueError('Detector study is not complete')
    reference = read(dest / 'reference_evaluation/final_check.json')
    if reference['status'] != 'passed':
        raise ValueError('Independent polygon AP reference check not passed')
    results = read(dest / 'results.json'); selected = read(dest / 'selected_models.json')
    output = dest / 'paper_bundle'; output.mkdir(exist_ok=True)
    def copy_file(source, target):
        source = Path(source); target = output / target; target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(target) != sha(source):
            raise ValueError('Handoff package already contains a different artifact: ' + str(target))
        if not target.exists():
            shutil.copy2(source, target)
    for kind, spec in selected.items():
        if sha(spec['path']) != spec['sha256']:
            raise ValueError('Selected model changed')
        copy_file(spec['path'], 'models/yolo26n_obb_' + kind + '.onnx')
    fp = read(dest / 'FP32_selection.json')['selected']['proof']
    if sha(fp['checkpoint']) != fp['checkpoint_sha256']:
        raise ValueError('Native selected checkpoint changed')
    copy_file(fp['checkpoint'], 'models/selected_checkpoint.pt')
    for name in ['comparison.md', 'comparison.csv', 'results.json', 'verification.json', 'execution_manifest.json',
            'FP32_selection.json', 'quantization_selection.json', 'selected_models.json', 'source_receipt.json',
            'dataset.json', 'latency_intervals.json', 'GPU_preflight.json', 'software_checks.json',
            'calibration.json', 'dataset_audit_summary.json', 'original_work_preservation.json']:
        copy_file(dest / name, 'evidence/' + name)
    for name in ['schedule_completion_plan.json','schedule_completion.json','historical_lineage_recovery.json',
            'minmax_compatibility_addendum.json','final_preservation_check.json',
            'compatibility_software_checks.json','notebook_and_schedule_check.json']:
        if (dest/name).exists():copy_file(dest/name,'evidence/'+name)
    for path in (dest/'compatibility_source_snapshot').rglob('*'):
        if path.is_file():copy_file(path,'compatibility_source_snapshot/'+path.relative_to(dest/'compatibility_source_snapshot').as_posix())
    for name in ['verify_yolo_polygon_reference.py','audit_yolo_precision_ops.py','audit_yolo_vnlp_transfer.py',
            'yolo_paper_entry.py','complete_yolo_schedule.py','export_yolo_paper_bundle.py']:
        copy_file(ROOT/'scripts'/name,'auxiliary_source/'+name)
    for path in (dest/'sources/reference_evaluator').glob('*.whl'):
        copy_file(path,'reference_evaluator/'+path.name)
    for path in (dest/'candidates').glob('*/prepared.json'):
        copy_file(path,'quantization_candidate_receipts/'+path.parent.name+'/prepared.json')
    for path in (dest/'candidates').glob('*/val.json'):
        copy_file(path,'quantization_candidate_receipts/'+path.parent.name+'/val.json')
    for path in (dest/'candidates').glob('*/speed.json'):
        copy_file(path,'quantization_candidate_receipts/'+path.parent.name+'/speed.json')
    for path in (dest/'FP32_candidates').glob('*/*.json'):
        if '.partial.' not in path.name:copy_file(path,'FP32_candidate_receipts/'+path.parent.name+'/'+path.name)
    for name in ['protocol.json','complete.json']:
        copy_file(dest/'training'/name,'evidence/training_'+name)
    if (dest/'precision_diagnostics/precision_ops.json').exists():
        copy_file(dest/'precision_diagnostics/precision_ops.json','evidence/precision_ops.json')
    if (dest/'VNLP_transfer/summary.json').exists():
        copy_file(dest/'VNLP_transfer/summary.json','supplementary/VNLP_source_AABB_summary.json')
        copy_file(dest/'VNLP_transfer/comparison.md','supplementary/VNLP_source_AABB_table.md')
        copy_file(dest/'VNLP_transfer/manifest.json','supplementary/VNLP_source_AABB_manifest.json')
        for path in (dest/'VNLP_transfer').glob('*/*.json'):
            if '.partial.' not in path.name:copy_file(path,'supplementary/VNLP_receipts/'+path.relative_to(dest/'VNLP_transfer').as_posix())
    for path in (dest/'training/fragments').rglob('*.json'):
        copy_file(path,'evidence/training_fragments/'+path.relative_to(dest/'training/fragments').as_posix())
    copy_file(dest / 'reference_evaluation/final_check.json', 'evidence/independent_polygon_AP_check.json')
    copy_file(ROOT / 'configs/detection/roboflow_paper.json', 'configs/roboflow_paper.json')
    for path in (dest / 'source_snapshot').rglob('*'):
        if path.is_file():
            copy_file(path, 'source_snapshot/' + path.relative_to(dest / 'source_snapshot').as_posix())
    for path in (dest / 'test').glob('*.json'):
        if '.partial.' not in path.name:
            copy_file(path, 'accuracy_receipts/' + path.name)
    for path in (dest / 'passes').glob('*/round_[0-9].json'):
        copy_file(path, 'timing_receipts/' + path.relative_to(dest / 'passes').as_posix())
    text = '% Requires \\usepackage{booktabs}\n\\begin{table*}[t]\n\\centering\n\\caption{YOLO26n-OBB on restored Roboflow v1 with exact polygon IoU. CPU latency uses four physical P cores of Intel Core i5-14600K, batch 1, five independent process rounds.}\n'
    text += '\\label{tab:yolo26-obb-quantization}\n\\begin{tabular}{lrrrrrrrr}\n\\toprule\n'
    text += 'Precision & AP$_{50}$ & AP$_{50:95}$ & P & R & ms/image $\\pm$ SD & FPS & Speedup & MB \\\\\n\\midrule\n'
    for r in results:
        name = {'fp32': 'FP32', 'int8': 'INT8 mixed', 'int4': 'INT4 W4A32 mixed'}[r['kind']]
        if not r['quality_gate']:
            name += '$^{\\dagger}$'
        text += f"{name} & {r['AP50']:.4f} & {r['AP50_95']:.4f} & {r['Precision']:.4f} & {r['Recall']:.4f} & {r['Speed']:.3f} $\\pm$ {r['Speed_std']:.3f} & {r['FPS']:.2f} & {r['Speedup']:.2f}$\\times$ & {r['Size_MB']:.3f} \\\\\n"
    text += '\\bottomrule\n\\end{tabular}\n\\end{table*}\n'
    (output / 'comparison.tex').write_text(text, encoding='utf-8')
    epochs = len((dest / 'training/results.csv').read_text(encoding='utf-8').splitlines()) - 1
    summary = {'epochs_completed': epochs, 'maximum_epochs': config()['additional_training']['epochs'],
        'selected_export_checkpoint': read(dest / 'FP32_selection.json')['selected']['name'],
        'native_screen_best_epoch': read(dest / 'training/paper_selection.json')['epoch'],
        'selected_export_epoch': epochs if read(dest/'FP32_selection.json')['selected']['name']=='last' else None,
        'seed': config()['seed'], 'batch': config()['additional_training']['batch'], 'workers': config()['additional_training']['workers'],
        'source_version': 1, 'source_archive_sha256': config()['expected_archive_sha256'],
        'independent_reference_AP_passed': True, 'global_optimum_claimed': False}
    save(output / 'study_summary.json', summary)
    notes = '''YOLO26n-OBB paper handoff

This package contains three deployed ONNX artifacts, the selected PyTorch checkpoint,
actual per-image predictions/GT and five-process CPU timing receipts, a frozen source
snapshot, CSV/Markdown/LaTeX tables, and checksums. Source snapshot belongs to the
vn-lpr-pipeline repository; use the full repository and pinned environments to rerun.
The raw image archive is kept separately, not repacked here.

Dataset: Thaos Workspace, Vietnamese License Plate, Roboflow version1, CC BY4.0.
https://universe.roboflow.com/thaos-workspace-ciocz/vietnamese-license-plate-ypfnp/dataset/1
Prepared split: 3591 train / 515 val / 258 test, 5252 OBB labels. The export has
offline augmentation; the split is not a new independent capture or proof of every
vehicle identity being independent. Original polygon labels are converted into
enclosing rotated rectangles with validated border padding, not text-line boxes.

Fresh initialization: official DOTA-pretrained yolo26n-obb.pt. Pinned training
Ultralytics8.4.14 / Torch2.8.0+cu128. Two discarded resource probes are disclosed in
the study folder; no pilot weights enter final selection. Native training retains
confidence0.01. Saved paper_best/best/last snapshots are then compared at confidence
0.001 using complete validation before quantization or new test evaluation.

AP: exact polygon intersection, confidence-ranked one-to-one matching, COCO101 mean.
Official Ultralytics8.4.231 geometry/matching/AP was loaded separately for independent
checks on the same receipts; the training installation was not upgraded.
https://docs.ultralytics.com/tasks/obb/#val
Legacy ProbIoU values are not directly comparable with this table.

P/R: fixed confidence0.25, polygonIoU0.5, maxDet20. INT8 activation calibration uses
256 train images only. Precision candidates are selected on validation; no test score
selects a checkpoint, quantization scope or threshold. INT8 and INT4 retain FP32 parts;
read the scopes and validation quality gates in quantization_selection.json.
https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html

CPU: i5-14600K, logicalCPUs0/2/4/6 (four physical P cores), ORT1.20.1 intra4/inter1,
OpenCV1, spinning off, warmup20, batch1, five independent processes per model.
Latency includes letterbox+ONNX+decode, excludes I/O, model startup, progress, OCR.
SD is sampleSD of five round means; speedup uses the slowest selected variant as1.
This table does not establish a global optimum, unseen-source generalization,
accuracy confidence intervals, energy efficiency or whole OCR system FPS.

The original150-epoch cosine schedule is completed, including the final mosaic-off
phase. If nativepatience30 ended an intermediate fragment early, a documented
optimizer/scaler/EMA checkpoint resume completed the same model chain to epoch150;
the schedule plan and fragment addenda retain the exact history. No test score
made this decision. Native validation/test source splits contain no known negative
images, so pure empty-scene false-positive behavior is not established.

ORT1.20.1 MinMax calibration has a full-buffer clearing defect. The disclosed
process-local compatibility fix reduces and merges each four-image buffer before
clearing it, and verifies all256 train samples were consumed. Regression checks
compare streaming ranges with all-sample MinMax, including early extreme values.
Installed ORT and the frozen study core remain unchanged; the additional code,
hashes and candidate preparation evidence are included separately in this bundle.
'''
    (output / 'README.txt').write_text(notes, encoding='utf-8')
    mapping = {p.relative_to(output).as_posix(): sha(p) for p in output.rglob('*') if p.is_file() and p.name != 'bundle_manifest.json'}
    save(output / 'bundle_manifest.json', {'files_sha256': mapping, 'script_sha256': sha(__file__)})
    archive = dest / 'yolo26n_obb_paper_bundle.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as stream:
        for p in sorted(output.rglob('*')):
            if p.is_file(): stream.write(p, 'yolo26n_obb_paper_bundle/' + p.relative_to(output).as_posix())
    receipt = {'status': 'complete', 'directory': str(output), 'zip': str(archive), 'zip_sha256': sha(archive),
        'zip_bytes': archive.stat().st_size, 'files': len(mapping), 'contains_raw_images': False}
    save(dest / 'paper_bundle.json', receipt); return receipt


if __name__ == '__main__':
    print(json.dumps(run()))
