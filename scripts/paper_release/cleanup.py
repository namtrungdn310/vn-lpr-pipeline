"""Remove only regenerable detector caches and incomplete new downloads."""
from pathlib import Path
from .common import ROOT,config,save


def run(folder):
    removed=[];allowed=(ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f').resolve()
    for model in ['PP-OCRv4_mobile','PP-OCRv5_mobile','PP-OCRv6_small','PP-OCRv6_tiny']:
        cache=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/model/'inference_cache'
        if not cache.exists():continue
        target=cache.resolve()
        if target.name!='inference_cache' or not target.is_relative_to(allowed):raise ValueError('Cache cleanup path escaped intended study')
        for file in cache.rglob('*.npz'):
            if file.is_symlink() or not file.resolve().is_relative_to(target):raise ValueError('Cache cleanup encountered an unsafe link')
            size=file.stat().st_size;file.unlink();removed.append({'path':str(file),'bytes':size,'reason':'Regenerable DET logits; graph/inputs and validation predictions retained.'})
    release_root=folder.resolve()
    for pattern in ['*.download','*.pending']:
        for file in folder.rglob(pattern):
            if file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(release_root):
                size=file.stat().st_size;file.unlink();removed.append({'path':str(file),'bytes':size,'reason':'Incomplete temporary new-release file.'})
    report={'removed_count':len(removed),'freed_bytes':sum(x['bytes'] for x in removed),'removed':removed,
        'preserved':'All model weights/checkpoints/optimizers, ONNX exports, labels, split records, B0/B1 passes and diagnostic results.'}
    save(folder/'cleanup_report.json',report);return report
