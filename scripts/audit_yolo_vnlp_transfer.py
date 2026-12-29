"""Zero-shot VNLP source-AABB diagnostic after Roboflow precision selection.

No new configuration, threshold, checkpoint or calibration is selected here.
This is different GT geometry from the main rotated-box paper evaluation.
"""
import argparse
from pathlib import Path

from scripts.roboflow_paper.common import folder, read, save, sha, memory, cpu, validate
from scripts.detection_paper.metrics import aabb_quad, envelope, average_precision, operating

DATASET = Path(r'D:\training\vn-lpr-pipeline\runs\yolo_paper_20261208\full_scene\dataset.json')


def run():
    from plate_detection.data import read_image
    from scripts.roboflow_paper.evaluate import detector
    validate()
    if not (folder() / 'handoff.json').exists():
        raise ValueError('Run only after the primary test decisions and timing are complete')
    cpu(); memory(6); data = read(DATASET); selected = read(folder() / 'selected_models.json')
    dest = folder() / 'VNLP_transfer'; dest.mkdir(exist_ok=True)
    context = {'dataset_sha256': sha(DATASET), 'selection_sha256': sha(folder() / 'selected_models.json'),
        'code_sha256': sha(__file__), 'test_used_for_selection': False,
        'geometry': 'AABB envelope of predicted OBB versus source AABB; NOT OBB mAP',
        'source_labels_exhaustive_human_review': False, 'curated_source_not_new_independent_capture': True}
    path = dest / 'manifest.json'
    if path.exists() and read(path) != context:
        raise ValueError('Transfer diagnostic source changed')
    save(path, context)
    summaries = []
    for split in ['val', 'test']:
        rows = [r for r in data['rows'] if r['split'] == split]
        for kind, spec in selected.items():
            if sha(spec['path']) != spec['sha256']:
                raise ValueError('Selected model changed')
            output = dest / split / (kind + '.json')
            expected = {'manifest_sha256': sha(path), 'model_sha256': spec['sha256'], 'split': split}
            if output.exists():
                value = read(output)
                if value['provenance'] != expected:
                    raise ValueError('Transfer receipt changed')
            else:
                partial = output.with_suffix('.partial.json')
                ledger = read(partial) if partial.exists() else {'provenance': expected, 'records': {}}
                if ledger['provenance'] != expected:
                    raise ValueError('Partial transfer receipt changed')
                infer = detector(Path(spec['path']), ap=True)
                for i, row in enumerate(rows, 1):
                    if row['id'] not in ledger['records']:
                        if sha(row['path']) != row['image_sha256']:
                            raise ValueError('Full-scene source image changed')
                        predicted = infer(read_image(row['path']))
                        ledger['records'][row['id']] = {'id': row['id'], 'image_sha256': row['image_sha256'],
                            'gt': [aabb_quad(p['bbox']) for p in row['plates']],
                            'predictions': [{**p, 'oriented_quad': p['quad'], 'quad': envelope(p['quad'])} for p in predicted]}
                    if i % 16 == 0 or i == len(rows):
                        memory(); save(partial, ledger)
                        save(dest / 'state.json', {'phase': 'VNLP_source_AABB_' + split, 'model': kind,
                            'completed': i, 'total': len(rows), 'progress_percent': round(100*i/len(rows), 2)})
                records = [ledger['records'][r['id']] for r in rows]
                value = {'provenance': expected, 'AP': average_precision(records), 'operating': operating(records),
                    'records': records, 'images': len(rows), 'GT': sum(len(r['gt']) for r in records),
                    'test_used_for_selection': False, 'not_OBB_mAP': True}
                save(output, value)
            summaries.append({'split': split, 'kind': kind, 'AP50_AABB': value['AP']['AP50'],
                'AP50_95_AABB': value['AP']['AP50_95'], **value['operating'], 'images': value['images']})
    result = {'status': 'complete', 'context': context, 'rows': summaries, 'not_OBB_mAP': True}
    save(dest / 'summary.json', result)
    text = '| Split | Precision | AP50 AABB (%) | AP50–95 AABB (%) | P (%) | R (%) |\n|---|---|---:|---:|---:|---:|\n'
    for r in summaries:
        text += f"| {r['split']} | {r['kind']} | {r['AP50_AABB']:.4f} | {r['AP50_95_AABB']:.4f} | {r['Precision']:.4f} | {r['Recall']:.4f} |\n"
    text += '\nZero-shot source-AABB diagnostic on the curated full-scene VNLP set. These AP numbers are not rotated-box AP and cannot be compared directly with the Roboflow OBB table. No result selected a model, threshold or quantization configuration. Exhaustiveness and independent plate identities remain unverified.\n'
    (dest / 'comparison.md').write_text(text, encoding='utf-8'); return result


if __name__ == '__main__':
    run()
