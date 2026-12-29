"""Two bounded follow-up fine-tunes; square FP32 validation and safe resume."""
from copy import copy
import os
import shutil

from scripts.yolo_capacity_common import ROOT,config,folder,baseline,read,save,sha,memory,state,validate
os.environ['YOLO_CONFIG_DIR']=str(folder()/'ultralytics_settings')
os.environ['YOLO_AUTOINSTALL']='false'

import torch
from ultralytics import YOLO
from ultralytics.data.build import build_yolo_dataset
from scripts.roboflow_paper.train import ExactPolygonTrainer,ExactPolygonValidator
os.environ['YOLO_CONFIG_DIR']=str(folder()/'ultralytics_settings')


class SquareFP32Validator(ExactPolygonValidator):
    def __call__(self,trainer=None,model=None):
        previous=trainer.amp if trainer is not None else None
        try:
            if trainer is not None:trainer.amp=False
            return super().__call__(trainer=trainer,model=model)
        finally:
            if trainer is not None:trainer.amp=previous
    def preprocess(self,batch):
        self.square_shapes=getattr(self,'square_shapes',set())
        self.square_shapes.add(tuple(batch['img'].shape[-2:]))
        if batch['img'].shape[-1]!=self.args.imgsz or batch['img'].shape[-2]!=self.args.imgsz:
            raise ValueError('Validation must use the declared square deployment shape')
        return super().preprocess(batch)


class SquareTrainer(ExactPolygonTrainer):
    def build_dataset(self,img_path,mode='train',batch=None):
        stride=max(int(self.model.stride.max()),32)
        return build_yolo_dataset(self.args,img_path,batch,self.data,mode=mode,rect=False,stride=stride)
    def get_validator(self):
        self.loss_names='box_loss','cls_loss','dfl_loss','angle_loss'
        return SquareFP32Validator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),_callbacks=self.callbacks)


def run(name):
    from scripts.training_memory_preflight import configure_training_cpu
    from ocr.paddle_suite_state import model_lock
    plan=validate();cfg=config();spec=next(t for t in cfg['trials'] if t['name']==name)
    dest=folder()/'trials'/name
    if (dest/'complete.json').exists():return read(dest/'complete.json')
    configure_training_cpu();torch.set_num_threads(8)
    if not torch.cuda.is_available():raise ValueError('GPU required')
    args={**read(baseline()/'training/protocol.json')['args'],
        'epochs':cfg['epochs'],'patience':cfg['epochs'],'batch':spec['batch'],'imgsz':spec['imgsz'],
        'workers':cfg['workers'],'lr0':cfg['lr0'],'lrf':.1,'warmup_epochs':1.,'warmup_bias_lr':0.,
        'mosaic':0.,'close_mosaic':0,'degrees':3.,'translate':.05,'scale':.1,
        'hsv_h':.015,'hsv_s':.3,'hsv_v':.2,'save_period':5,'conf':.001,'max_det':300}
    protocol={'args':args,'plan_sha256':sha(folder()/'plan.json'),'initial_checkpoint_sha256':plan['initial_checkpoint_sha256'],
        'initialization':'Fine-tune selected base150 checkpoint; new AdamW optimizer, not optimizer resume.',
        'validation':'Square FP32 at trial image size, exact polygon AP, confidence0.001; deployment640 candidate selection follows export.',
        'test_used':False,'architecture_changed':False,'dataset_sha256':plan['dataset_sha256']}
    if (dest/'protocol.json').exists() and read(dest/'protocol.json')!=protocol:raise ValueError('Trial protocol changed')
    save(dest/'protocol.json',protocol)
    with model_lock(dest):
        memory(10)
        checkpoint=dest/'resume.pt'
        model=YOLO(str(checkpoint if checkpoint.exists() else plan['initial_checkpoint']),task='obb')
        if not (dest/'GPU_preflight.json').exists():
            probe=YOLO(plan['initial_checkpoint'],task='obb').model.float().cuda().train()
            for parameter in probe.parameters():parameter.requires_grad_(True)
            from types import SimpleNamespace
            from ultralytics.cfg import DEFAULT_CFG_DICT
            probe.args=SimpleNamespace(**DEFAULT_CFG_DICT)
            batch=spec['batch'];pixels=torch.rand(batch,3,spec['imgsz'],spec['imgsz'],device='cuda')
            target={'img':pixels,'batch_idx':torch.arange(batch,device='cuda'),'cls':torch.zeros(batch,1,device='cuda'),
                'bboxes':torch.tensor([[.5,.5,.3,.15,0.]],device='cuda').repeat(batch,1)}
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast(device_type='cuda',dtype=torch.float16):loss,_=probe.loss(target);total=loss.sum()
            if not torch.isfinite(total):raise ValueError('Nonfinite CUDA preflight loss')
            total.backward();torch.cuda.synchronize();free,capacity=torch.cuda.mem_get_info()
            if free<2*2**30:raise ValueError('Less than2GiB VRAM headroom')
            save(dest/'GPU_preflight.json',{'status':'passed','batch':batch,'imgsz':spec['imgsz'],'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
                'free_GiB':free/2**30,'loss':float(total.detach()),'optimizer_step_performed':False})
            del probe,pixels,target,total,loss;torch.cuda.empty_cache()
        def epoch_start(trainer):trainer._capacity_steps=0
        def batch_end(trainer):
            memory();trainer._capacity_steps+=1
            state('GPU_fine_tuning',trainer.epoch*len(trainer.train_loader)+trainer._capacity_steps,
                trainer.epochs*len(trainer.train_loader),model=name,epoch=trainer.epoch+1,epochs=trainer.epochs,
                batch=trainer._capacity_steps,batches=len(trainer.train_loader))
        def saved(trainer):
            scores=trainer.validator.exact_scores;score=[scores['AP']['AP50_95'],scores['operating']['Recall'],scores['AP']['AP50']]
            selection=dest/'selection.json';old=read(selection) if selection.exists() else None
            if old is None or score>old['score']:
                target=dest/'weights/paper_best.pt';shutil.copy2(trainer.last,target)
                save(selection,{'epoch':trainer.epoch+1,'score':score,'checkpoint':str(target),'checkpoint_sha256':sha(target),
                    'scores':scores,'validation_shapes':[list(x) for x in trainer.validator.square_shapes],'test_used':False})
            pending=checkpoint.with_suffix('.pending.pt');shutil.copy2(trainer.last,pending);pending.replace(checkpoint)
            save(dest/'resume.json',{'epoch':trainer.epoch+1,'checkpoint_sha256':sha(checkpoint),'optimizer_preserved':True})
        model.add_callback('on_train_epoch_start',epoch_start);model.add_callback('on_train_batch_end',batch_end);model.add_callback('on_model_save',saved)
        if checkpoint.exists():model.train(trainer=SquareTrainer,resume=True,device=0,workers=cfg['workers'])
        else:model.train(trainer=SquareTrainer,data=str(baseline()/'dataset/data.yaml'),project=str(folder()/'trials'),name=name,exist_ok=True,**args)
        result={'status':'complete','epochs':cfg['epochs'],'selected':read(dest/'selection.json'),'protocol_sha256':sha(dest/'protocol.json'),'test_used':False}
        save(dest/'complete.json',result);return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('name');run(parser.parse_args().name)
