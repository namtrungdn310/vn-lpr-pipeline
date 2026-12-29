"""Publish new measured evidence separately from legacy ProbIoU tables."""
import csv
import json
import math
from pathlib import Path
import statistics

from .common import ROOT, config, folder, read, save, sha, sources


def table():
    dest = folder(); cfg = config(); results = read(dest / 'results.json') if (dest / 'results.json').exists() else []
    text = '**YOLO26n-OBB · Roboflow v1 · exact polygon IoU · i5-14600K, 4 lõi P vật lý.**\n\n'
    if not results:
        return text + 'Chưa có dòng nào đủ năm vòng đo CPU; không thay bằng số lịch sử.\n'
    text += '| Rank | Model | mAP50 (%) | mAP50–95 (%) | P (%) | R (%) | Speed ± SD (ms/ảnh) | FPS | Speedup | Size (MB) | Val gate |\n'
    text += '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n'
    for r in results:
        text += f"| {r['Rank']} | {r['Model']} | {r['AP50']:.4f} | {r['AP50_95']:.4f} | {r['Precision']:.4f} | {r['Recall']:.4f} | {r['Speed']:.3f} ± {r['Speed_std']:.3f} | {r['FPS']:.2f} | {r['Speedup']:.2f}× | {r['Size_MB']:.3f} | {'Đạt' if r['quality_gate'] else 'Không đạt'} |\n"
    if len(results) < 3:
        text += f'\nBảng tạm {len(results)}/3; rank và speedup chỉ chốt khi đủ ba dòng.\n'
    text += '\nCùng một checkpoint FP32 được chọn bằng validation. INT8 hiệu chuẩn từ 256 ảnh train; INT4 chỉ nén weight của các pointwise Conv đủ điều kiện. Detector head và các phép còn lại giữ FP32; không gọi toàn mạng là INT8/INT4.\n'
    for r in results:
        text += f"\n- **{r['kind']}**: {r['scope']}"
    text += '\n\nP/R tại confidence 0,25, polygon IoU 0,5, maxDet=20. AP dùng confidence≥0,001, maxDet=300, 101 mức recall. Một lớp biển số nên mAP bằng AP của lớp đó. Metric polygon IoU khác ProbIoU trong hồ sơ Ultralytics 8.4.14 cũ; không so trực tiếp hai bộ số.\n'
    text += '\nSpeed gồm letterbox + ONNX + decode trên mỗi ảnh toàn cảnh; không gồm đọc file, khởi tạo, ghi tiến độ, crop hoặc OCR. Batch1, ORT intra4/inter1, OpenCV1, tắt spinning, warmup20, năm process đo độc lập. SD là SD mẫu của năm trung bình vòng; Speedup lấy bản chậm nhất làm 1. Không suy ra FPS toàn hệ thống OCR từ đây.\n'
    text += '\nDataset: 3.591 train / 515 val / 258 test, 5.252 OBB; giữ đúng phép chuẩn hóa, đệm biên và cách ly các nhóm đã duyệt. Đây là bộ công khai với ảnh train đã tăng cường offline, chưa chứng nhận mọi danh tính xe độc lập hoặc mọi nguồn pretraining. Không có claim tối ưu toàn cục.\n'
    return text


def publish():
    text = table(); dest = folder(); (dest / 'comparison.md').write_text(text, encoding='utf-8')
    for name in ['07_quantize_yolo26_obb.ipynb', '14_yolo26_obb_paper.ipynb']:
        path = ROOT / 'notebooks' / name
        if not path.exists():
            continue
        book = read(path); changed = False
        for cell in book['cells']:
            if cell.get('metadata', {}).get('roboflow_paper_table'):
                cell['outputs'] = [{'output_type': 'display_data', 'data': {'text/markdown': text, 'text/plain': text}, 'metadata': {}}]
                cell['execution_count'] = None
                cell['metadata']['rendered_from_saved_measurements'] = True; changed = True
        if changed:
            path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return text


def finalize():
    from .evaluate import collect
    from .common import validate
    cfg = config(); dest = folder(); validate(); results = collect()
    if len(results) != 3 or len(list((dest / 'passes').glob('*/round_[0-9].json'))) != 3 * cfg['rounds']:
        raise ValueError('Three-precision five-pass detector table incomplete')
    baseline = ROOT / 'runs/plate_detection/yolo26n_obb'
    if sha(baseline / 'weights/best.pt') != cfg['baseline_checkpoint_sha256'] or sha(baseline / 'onnx/model.onnx') != cfg['baseline_onnx_sha256']:
        raise ValueError('Historical baseline changed')
    # Recompute every final AP from saved, identified predictions and actual GT.
    from scripts.detection_paper.metrics import average_precision, operating
    from .evaluate import protocol
    from pathlib import Path
    selected = read(dest / 'selected_models.json')
    for kind, spec in selected.items():
        value = read(dest / 'test' / (kind + '.json'))
        if value['protocol'] != protocol(Path(spec['path']), 'test'):
            raise ValueError('Test receipt changed')
        if value['AP'] != average_precision(value['records']) or value['operating'] != operating(value['records'], cfg['confidence'], cfg['max_det'], cfg['match_iou']):
            raise ValueError('Final metric arithmetic changed')
    text = publish()
    fields = ['Rank', 'Model', 'AP50', 'AP50_95', 'Precision', 'Recall', 'Speed', 'Speed_std', 'FPS', 'Speedup', 'Size_MB', 'quality_gate', 'scope']
    with (dest / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(results)
    selection = read(dest / 'FP32_selection.json'); training = read(dest / 'training/complete.json')
    intervals = {r['kind']: {'latency_mean_ms': r['Speed'],
        '95pct_t_interval_of_round_means_ms': [r['Speed'] - 2.776445105 * r['Speed_std']/math.sqrt(5), r['Speed'] + 2.776445105 * r['Speed_std']/math.sqrt(5)],
        'note': 'Five independent-process round means; not an accuracy uncertainty interval.'} for r in results}
    save(dest / 'latency_intervals.json', intervals)
    value = {'status': 'complete', 'rows': 3, 'test_images': 258, 'timing_passes': 15,
        'actual_polygon_IoU_verified': True, 'predictions_stable_across_rounds': True,
        'source_archive_sha256': cfg['expected_archive_sha256'], 'data_sha256': sha(dest / 'dataset.json'),
        'execution_manifest_sha256': sha(dest / 'execution_manifest.json'),
        'selected_models_sha256': sha(dest / 'selected_models.json'),
        'selected_checkpoint': selection['selected']['proof']['checkpoint'],
        'selected_checkpoint_sha256': selection['selected']['proof']['checkpoint_sha256'],
        'training_selected_epoch': training['selected']['epoch'], 'fresh_initialization': 'official DOTA',
        'one_main_training_run': True, 'resource_pilots_disclosed': True,
        'calibration_split': 'train', 'selection_split': 'val', 'test_used_for_selection': False,
        'all_quantization_validation_gates_passed': all(r['quality_gate'] for r in results),
        'old_baseline_preserved': True, 'notebook': 'notebooks/14_yolo26_obb_paper.ipynb',
        'paper_claim': cfg['paper_claim'], 'full_system_OCR_FPS_claimed': False,
        'human_identity_independence_certified': False}
    save(dest / 'verification.json', value)
    (dest / 'HANDOFF.txt').write_text(text + '\n' + json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    save(dest / 'handoff.json', value); return value
