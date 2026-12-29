"""Tables distinguish restored full-scene diagnostics from historical OBB scores."""
import json
from .common import ROOT, config, folder, read, save, sha


def tables():
    dest = folder(); cfg = config(); texts = []
    texts.append('**YOLO trên ảnh VNLP toàn cảnh — đối chiếu AABB nguồn, không phải mAP OBB.**\n')
    texts.append('| Split | Detector | AP50 (%) | AP50–95 (%) | P (%) | R (%) | Ảnh |\n|---|---|---:|---:|---:|---:|---:|')
    for split in ['val', 'test']:
        for kind in cfg['model_hashes']:
            path = dest / 'ap' / split / (kind + '.json')
            if path.exists():
                r = read(path); ap = r['AP']; op = r['operating']
                texts.append(f"| {split} | YOLO26n-OBB {kind} | {ap['AP50']:.4f} | {ap['AP50_95']:.4f} | {op['Precision']:.4f} | {op['Recall']:.4f} | {r['images']} |")
    texts.append('\nHộp dự đoán xoay được lấy bao AABB trước khi so với AABB GT gốc. AP: 101 mức recall, confidence ≥0,001, maxDet=300. P/R: confidence 0,25, maxDet=20, IoU 0,5. Nhãn nguồn chưa được rà đủ mọi biển nhìn thấy; tập này đã tham gia quá trình tuyển chọn OCR, không phải holdout mới.\n')
    outputs = read(dest / 'results.json') if (dest / 'results.json').exists() else []
    det = [r for r in outputs if r['scope'] == 'detector']
    if det:
        slowest = max(r['Speed'] for r in det)
        texts.append('**Đo riêng detector trên toàn cảnh — i5-14600K.**\n')
        texts.append('| Detector | ms/cảnh ± SD | FPS | Speedup |\n|---|---:|---:|---:|')
        for r in sorted(det, key=lambda r: r['Speed']):
            texts.append(f"| YOLO26n-OBB {r['kind']} | {r['Speed']:.3f} ± {r['Speed_std']:.3f} | {r['FPS']:.2f} | {slowest/r['Speed']:.2f}× |")
    full = [r for r in outputs if r['scope'] == 'full' and r['kind'] == 'fp32']
    if full:
        slowest = max(r['Speed'] for r in full)
        texts.append('\n**YOLO FP32 → crop → OCR FP32, đủ mọi detection; điểm theo AABB nguồn.**\n')
        texts.append('| Rank | OCR | ACC (%) | CER (%) | ms/cảnh ± SD | FPS | Speedup |\n|---:|---|---:|---:|---:|---:|---:|')
        for rank, r in enumerate(sorted(full, key=lambda r: (-r['ACC'], r['CER'])), 1):
            texts.append(f"| {rank} | {r['ocr']} | {r['ACC']:.4f} | {r['CER']:.4f} | {r['Speed']:.3f} ± {r['Speed_std']:.3f} | {r['FPS']:.2f} | {slowest/r['Speed']:.2f}× |")
        if len(full) < 7:
            texts.append(f'\nBảng tạm: {len(full)}/7 pipeline đã đủ năm vòng; rank/speedup sẽ đổi khi đủ bảy.')
    mixed = [r for r in outputs if r['scope'] == 'full' and r['ocr'] == 'VietLPR_v1']
    if mixed:
        texts.append('\n**Thay độ chính xác số của YOLO, giữ nguyên OCR VietLPR_v1 FP32.**\n')
        texts.append('| YOLO | ACC (%) | CER (%) | ms/cảnh ± SD | FPS |\n|---|---:|---:|---:|---:|')
        for r in mixed:
            texts.append(f"| {r['kind']} | {r['ACC']:.4f} | {r['CER']:.4f} | {r['Speed']:.3f} ± {r['Speed_std']:.3f} | {r['FPS']:.2f} |")
    texts.append('\nMỗi dòng speed chỉ hiện khi đủ năm process đo độc lập; SD là SD mẫu của năm trung bình vòng. Bốn lõi P vật lý, ORT intra=4/inter=1, OpenCV=1, tắt spinning, batch=1, warmup=20. Full pipeline tự chạy lại YOLO và toàn bộ OCR ở từng ảnh/từng vòng; không cộng FPS thành phần. Không gồm đọc file, nạp model hoặc ghi tiến độ.')
    texts.append('\nINT8 YOLO là QDQ backbone, phần khác FP32; INT4 YOLO là W4A32 cho Conv 1×1 đủ điều kiện. Không gọi toàn hệ thống là INT8/INT4. Chưa tái xác minh được AP OBB của Roboflow vì thiếu bản ảnh/nhãn gốc. Các số lịch sử ở notebook 07 được giữ riêng.')
    return '\n'.join(texts) + '\n'


def update_notebooks(text):
    # Only the study-tagged cell can be refreshed; never run training/notebook cells.
    for name in ['07_quantize_yolo26_obb.ipynb', '13_evaluate_detector_full_pipeline.ipynb']:
        path = ROOT / 'notebooks' / name
        if not path.exists():
            continue
        book = read(path); changed = False
        for cell in book['cells']:
            if cell.get('metadata', {}).get('detection_paper_table'):
                cell['outputs'] = [{'output_type': 'display_data', 'data': {'text/markdown': text, 'text/plain': text}, 'metadata': {}}]
                cell['execution_count'] = None
                cell['metadata']['rendered_from_stored_measurements'] = True
                changed = True
        if changed:
            path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def publish():
    text = tables(); dest = folder(); (dest / 'comparison.md').write_text(text, encoding='utf-8')
    update_notebooks(text)
    return text


def handoff():
    from .evaluate import tasks
    cfg = config(); dest = folder()
    expected = len(tasks()) * cfg['rounds']; done = len(list((dest / 'passes').glob('*/round_[0-9].json')))
    if done != expected:
        raise ValueError('Full diagnostic timing suite is incomplete')
    value = {'status': 'diagnostics_complete_pending_OBB_source_and_geometry', 'completed_passes': done,
        'expected_passes': expected, 'images': read(dest / 'full_scene/dataset.json')['counts'],
        'execution_manifest_sha256': sha(dest / 'execution_manifest.json'),
        'training_performed': False, 'detector_weights_changed': False,
        'notebook': 'notebooks/13_evaluate_detector_full_pipeline.ipynb',
        'old_checkpoints_preserved': True, 'full_pipeline_FPS_measured_directly': True,
        'OBB_test_revalidated': False, 'OBB_finetuning_complete': False,
        'source_AABB_diagnostic_only': True, 'limitations': cfg['limitations']}
    save(dest / 'handoff.json', value)
    (dest / 'HANDOFF.txt').write_text(publish() + '\n' + json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    return value
