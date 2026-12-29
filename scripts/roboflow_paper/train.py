"""One fresh GPU run, selected with exact polygon IoU on validation only."""
from copy import copy
import json
import os
from pathlib import Path
import random
import shutil
import time

from .common import ROOT, config, folder, read, save, sha, state, memory

# Set before importing Ultralytics, including spawned Windows loader workers.
_SETTINGS = folder() / 'ultralytics_settings'
_SETTINGS.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(_SETTINGS)
os.environ['YOLO_AUTOINSTALL'] = 'false'

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO, settings
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.models.yolo.obb.val import OBBValidator
from ultralytics.utils import ops
from scripts.detection_paper.metrics import average_precision, operating


class ExactPolygonValidator(OBBValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.exact_records = []

    def update_metrics(self, preds, batch):
        # Native stats are retained only as a clearly named historical comparison.
        super().update_metrics(preds, batch)
        for i, pred in enumerate(preds):
            gt = self._prepare_batch(i, batch)
            qg = ops.xywhr2xyxyxyxy(gt['bboxes'].float()).detach().cpu().numpy()
            qp = ops.xywhr2xyxyxyxy(pred['bboxes'].float()).detach().cpu().numpy()
            conf = pred['conf'].detach().float().cpu().numpy()
            self.exact_records.append({'id': gt['im_file'], 'gt': qg.tolist(),
                'predictions': [{'quad': q.tolist(), 'confidence': float(c)} for q, c in zip(qp, conf)]})

    def get_stats(self):
        native = super().get_stats()
        ap = average_precision(self.exact_records)
        cfg = config(); op = operating(self.exact_records, cfg['confidence'], cfg['max_det'], cfg['match_iou'])
        self.exact_scores = {'AP': ap, 'operating': op, 'native_ProbIoU_metrics_for_diagnosis_only': native}
        # Printed metrics, saved CSV and early-stopping fitness all use the same
        # exact polygon definition as exported ONNX evaluation.
        self.metrics.box.all_ap = np.array([[x['AP']/100 for x in ap['per_threshold']]])
        self.metrics.box.p = np.array([op['Precision']/100])
        self.metrics.box.r = np.array([op['Recall']/100])
        self.metrics.box.f1 = 2 * self.metrics.box.p * self.metrics.box.r / np.maximum(self.metrics.box.p + self.metrics.box.r, 1e-12)
        self.metrics.box.ap_class_index = np.array([0])
        result = {'metrics/precision(B)': op['Precision']/100, 'metrics/recall(B)': op['Recall']/100,
            'metrics/mAP50(B)': ap['AP50']/100, 'metrics/mAP50-95(B)': ap['AP50_95']/100,
            'fitness': ap['AP50_95']/100}
        return result


class ExactPolygonTrainer(OBBTrainer):
    def get_validator(self):
        self.loss_names = 'box_loss', 'cls_loss', 'dfl_loss', 'angle_loss'
        return ExactPolygonValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


def callbacks(model):
    def batch_end(trainer):
        memory()
        completed = trainer.epoch * len(trainer.train_loader) + trainer.batch_i + 1 if hasattr(trainer, 'batch_i') else trainer.epoch * len(trainer.train_loader)
        # Trainer exposes the actual batch index via our on_train_batch_start counter.
        step = getattr(trainer, '_paper_batch_done', 0) + 1; trainer._paper_batch_done = step
        state('GPU_training', trainer.epoch * len(trainer.train_loader) + step, trainer.epochs * len(trainer.train_loader),
            model='YOLO26n-OBB_fresh', epoch=trainer.epoch+1, epochs=trainer.epochs, batch=step, batches=len(trainer.train_loader))
    def epoch_start(trainer):
        trainer._paper_batch_done = 0
    def model_saved(trainer):
        memory()
        value = trainer.validator.exact_scores
        score = [value['AP']['AP50_95'], value['operating']['Recall'], value['AP']['AP50']]
        path = folder() / 'training/paper_selection.json'
        previous = read(path) if path.exists() else None
        if previous is None or score > previous['score']:
            target = Path(trainer.save_dir) / 'weights/paper_best.pt'
            pending = target.with_suffix('.pt.pending'); shutil.copy2(trainer.last, pending)
            for attempt in range(80):
                try:
                    pending.replace(target); break
                except PermissionError:
                    if attempt == 79: raise
                    time.sleep(.05)
            save(path, {'epoch': trainer.epoch+1, 'score': score, 'scores': value,
                'checkpoint': str(target), 'checkpoint_sha256': sha(target), 'selection_split': 'val', 'test_used': False})
        save(folder() / 'training/last_epoch.json', {'epoch': trainer.epoch+1, 'scores': value,
            'last_checkpoint': str(trainer.last), 'best_selection': read(path), 'updated': time.time()})
    model.add_callback('on_train_epoch_start', epoch_start)
    model.add_callback('on_train_batch_end', batch_end)
    model.add_callback('on_model_save', model_saved)


def gpu_preflight():
    from types import SimpleNamespace
    from ultralytics.cfg import DEFAULT_CFG_DICT
    memory(6)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; no CPU fallback')
    pretrained = folder() / 'sources/yolo26n-obb.pt'
    # Actual forward/backward kernels, not a CUDA-available-only test.
    model = YOLO(str(pretrained), task='obb').model.float().cuda().train()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
    torch.cuda.reset_peak_memory_stats()
    batch = config()['additional_training']['batch']
    pixels = torch.rand(batch, 3, 640, 640, device='cuda')
    target = {'img': pixels, 'batch_idx': torch.arange(batch, device='cuda'),
        'cls': torch.zeros(batch, 1, device='cuda'),
        'bboxes': torch.tensor([[.5, .5, .3, .15, 0.]], device='cuda').repeat(batch, 1)}
    try:
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            loss, parts = model.loss(target)
            total = loss.sum()
        if not torch.isfinite(total):
            raise RuntimeError('Nonfinite GPU preflight loss')
        total.backward(); torch.cuda.synchronize()
        allocated = torch.cuda.max_memory_allocated()/2**30
        free, capacity = torch.cuda.mem_get_info()
        if free < 2 * 2**30:
            raise RuntimeError('GPU preflight leaves less than 2 GiB VRAM headroom')
        result = {'status': 'passed', 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'GPU': torch.cuda.get_device_name(0), 'batch': batch, 'AMP': True,
            'peak_allocated_GiB': allocated, 'free_GiB': free/2**30, 'capacity_GiB': capacity/2**30,
            'loss': float(total.detach()), 'pretrained_sha256': sha(pretrained), 'weights_updated': False}
    finally:
        del model, target, pixels
        torch.cuda.empty_cache()
    save(folder() / 'GPU_preflight.json', result); return result


def run():
    from ocr.paddle_suite_state import model_lock
    cfg = config(); plan = cfg['additional_training']; dest = folder() / 'training'
    if ultralytics.__version__ != plan['native_version']:
        raise RuntimeError('Pinned Ultralytics version changed')
    settings.update({'sync': False, 'wandb': False, 'mlflow': False, 'clearml': False, 'comet': False, 'hub': False})
    from scripts.training_memory_preflight import configure_training_cpu
    configure_training_cpu(); torch.set_num_threads(8)
    with model_lock(dest):
        if (dest / 'complete.json').exists():
            return read(dest / 'complete.json')
        if not (folder() / 'GPU_preflight.json').exists():
            gpu_preflight()
        args = {'epochs': plan['epochs'], 'patience': plan['patience'], 'batch': plan['batch'], 'workers': plan['workers'],
            'device': 0, 'imgsz': 640, 'optimizer': 'AdamW', 'lr0': plan['lr0'], 'lrf': .01, 'cos_lr': True,
            'warmup_epochs': 3., 'weight_decay': .0005, 'amp': True, 'cache': False,
            'degrees': 10., 'translate': .1, 'scale': .3, 'shear': 0., 'perspective': 0., 'flipud': 0.,
            'fliplr': 0., 'mosaic': .5, 'close_mosaic': 15, 'mixup': 0., 'plots': False,
            'seed': cfg['seed'], 'deterministic': True, 'rect': False, 'save': True, 'save_period': -1, 'val': True}
        protocol = {'args': args, 'data_sha256': sha(folder() / 'dataset.json'), 'code_sha256': sha(__file__),
            'metric_code_sha256': sha(ROOT / 'scripts/detection_paper/metrics.py'), 'torch': torch.__version__,
            'ultralytics': ultralytics.__version__, 'pretrained_sha256': sha(folder() / 'sources/yolo26n-obb.pt'),
            'initialization': 'official DOTA pretrained, no old license-plate checkpoint', 'selection_split': 'val', 'test_used': False,
            'fitness': 'exact polygon AP50-95; paper_best deterministic ties on recall then AP50', 'bitwise_resume_guaranteed': False}
        path = dest / 'protocol.json'
        if path.exists() and read(path) != protocol:
            raise ValueError('Training protocol changed; do not overwrite previous checkpoints')
        save(path, protocol)
        last = dest / 'weights/last.pt'
        model = YOLO(str(last if last.exists() else folder() / 'sources/yolo26n-obb.pt'), task='obb')
        callbacks(model)
        if last.exists():
            model.train(trainer=ExactPolygonTrainer, resume=True)
        else:
            model.train(trainer=ExactPolygonTrainer, data=str(folder() / 'dataset/data.yaml'), project=str(folder()),
                name='training', exist_ok=True, **args)
        selected = read(dest / 'paper_selection.json')
        if sha(selected['checkpoint']) != selected['checkpoint_sha256']:
            raise ValueError('Selected validation checkpoint changed')
        value = {'status': 'complete', 'selected': selected, 'protocol_sha256': sha(path), 'test_used': False}
        save(dest / 'complete.json', value); return value


if __name__ == '__main__':
    run()
