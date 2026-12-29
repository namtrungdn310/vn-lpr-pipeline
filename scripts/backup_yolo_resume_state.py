"""Keep one validated optimizer-bearing shadow before native finalization strips it."""
import gc
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(r'D:\training\vn-lpr-pipeline\runs\yolo26_obb_paper_20261210')
os.environ['YOLO_CONFIG_DIR'] = str(BASE / 'ultralytics_settings')
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'


def run():
    import psutil
    import torch
    from ocr.cpu_protocol import topology
    from scripts.roboflow_paper.common import read, save, sha
    cores = topology(); highest = max(c['efficiency'] for c in cores)
    ecores = [c['logical'][0] for c in cores if c['efficiency'] < highest]
    if ecores:
        psutil.Process().cpu_affinity(ecores[:1])
    torch.set_num_threads(1)
    target = BASE / 'training/resumable_shadow.pt'; ledger = target.with_suffix('.json')
    copied = read(ledger)['epoch'] if ledger.exists() else 0
    while True:
        progress = BASE / 'training/last_epoch.json'
        if progress.exists():
            entry = read(progress); epoch = entry['epoch']
            if epoch > copied:
                source = Path(entry['last_checkpoint']); pending = target.with_suffix('.pt.pending')
                try:
                    shutil.copy2(source, pending)
                    checkpoint = torch.load(pending, map_location='cpu', weights_only=False)
                    valid = checkpoint.get('optimizer') is not None and checkpoint.get('epoch') == epoch-1
                    del checkpoint; gc.collect()
                    if valid:
                        pending.replace(target)
                        save(ledger, {'epoch': epoch, 'checkpoint': str(target), 'sha256': sha(target),
                            'source_last_checkpoint': str(source), 'optimizer_preserved': True,
                            'training_model_or_protocol_modified': False})
                        copied = epoch
                except (OSError, RuntimeError, EOFError):
                    pass  # source may be in its next atomic/native save; retain the last valid shadow
        if (BASE / 'training/complete.json').exists():
            return
        time.sleep(.25)


if __name__ == '__main__':
    run()
