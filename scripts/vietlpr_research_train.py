"""Isolated research training adapter; does not mutate the seven-model study."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['VN_LPR_OCR_CONFIG'] = str(ROOT/'configs/ocr/vnlp_training.json')


def capture_rng():
    import numpy as np
    import torch
    return {'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['cpu'].cpu())
    if state['cuda']: torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def atomic_torch_save(value, path):
    import torch
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        torch.save(value,stream); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


class EndToEndValidation:
    def __init__(self, source, cfg):
        import cv2
        from ocr.data import image,read_split
        from scripts.vietlpr_research_runtime import GeometryLPR
        self.source=source; self.cfg=cfg; self.crops=None; self.counts=None
        self.rows=read_split(cfg['dataset'],'val','det')
        self.images=[image(r['path']) for r in self.rows]
        f=ROOT/'runs/ocr_vnlp/VietLPR_v1/onnx'
        self.pinned=GeometryLPR(str(f/'det.onnx'),str(f/'rec.onnx'),str(f/'lpr_config.json'),threads=4)
        self.pinned.S=cfg['model']['det_size']
        self.pinned.rh=cfg['model']['rec_h']; self.pinned.rw=cfg['model']['rec_w']
        # Postprocess is shared with the original; geometry ordering is the only runtime correction.
        self.detector=None

    def detected_crops(self, model):
        from third_party.VietLPR_v2.inference import sort_lines
        s=self.source
        old=s.AMP; s.AMP=False
        try: probs=s.det_predict_probs(model,self.images,bs=64)
        finally: s.AMP=old
        crops=[]; counts=[]
        for im,prob in zip(self.images,probs):
            dets=s.det_postprocess(prob,im.shape[1],im.shape[0])
            qs=[q for q,c in dets]; order=sort_lines(qs)
            part=[self.pinned.crop(im,qs[j]) for j in order]
            crops.extend(part); counts.append(len(part))
        return crops,counts

    def __call__(self, task, model):
        from ocr.metrics import text_scores,normalize
        if task=='det':
            crops,counts=self.detected_crops(model)
            output=[]
            for start in range(0,len(crops),64): output.extend(self.pinned.recognize(crops[start:start+64]))
        else:
            if self.crops is None:
                import torch
                from ocr.torch_models import build_model
                detector=build_model(self.cfg,'det').to(self.source.DEVICE)
                checkpoint=torch.load(Path(self.source.OUT_DIR)/'det_best.pth',map_location='cpu',weights_only=False)
                detector.load_state_dict(checkpoint['model']); detector.eval()
                self.crops,self.counts=self.detected_crops(detector)
                del detector
            crops,counts=self.crops,self.counts
            old=self.source.AMP; self.source.AMP=False
            try: output=self.source.rec_predict(model,crops,bs=64) if crops else []
            finally: self.source.AMP=old
        predictions=[]; offset=0
        for n in counts:
            predictions.append(normalize(''.join(t for t,c in output[offset:offset+n]))); offset+=n
        return text_scores(predictions,[r['text'] for r in self.rows])


def research_loop(source, full_cfg, interval, validation):
    import torch
    from ocr.config import save_json
    run=Path(full_cfg['run_dir'])

    def loop(name, model, source_cfg, loader, step_fn, val_fn, epochs, lr):
        last=Path(source.OUT_DIR)/f'{name}_last.pth'; best_path=last.with_name(f'{name}_best.pth')
        opt=torch.optim.AdamW(source.param_groups(model,source.WEIGHT_DECAY),lr=lr,betas=(.9,.99))
        n_it=len(loader); total=epochs*n_it; warm=max(1,int(source.WARMUP_EPOCHS*n_it))
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/warm if i<warm else .02+.98*.5*(1+math.cos(math.pi*min(1.,(i-warm)/max(1,total-warm)))))
        scaler=torch.amp.GradScaler('cuda',enabled=source.AMP,init_scale=1024.)
        ema=source.ModelEMA(model,decay=1-1/max(100,2*n_it))
        start=0; best=None; hist=[]; bad=0;best_payload=None
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=False)
            if ck.get('research_cfg')!=full_cfg:raise ValueError('Research checkpoint configuration changed')
            model.load_state_dict(ck['model']);ema.ema.load_state_dict(ck['ema']);ema.n=ck['ema_n']
            opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched']);scaler.load_state_dict(ck['scaler'])
            start=ck['epoch']+1;best=ck['best'];hist=ck['hist'];bad=ck['bad'];restore_rng(ck['rng'])
            best_payload=ck.get('best_checkpoint')
            if best_payload is not None:atomic_torch_save(best_payload,best_path)
            elif best_path.exists():best_path.rename(best_path.with_name(f'{name}_uncommitted_best_{time.time_ns()}.pth'))
            print('RESEARCH_RESUME',name,start,flush=True)
        tick=0
        for ep in range(start,epochs):
            model.train(); loss_sum=0.; t0=time.monotonic()
            for batch_index,batch in enumerate(loader):
                with torch.autocast(source.DEVICE.type,dtype=torch.float16,enabled=source.AMP): loss=step_fn(model,batch)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                opt.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                previous_scale=scaler.get_scale()
                scaler.step(opt);scaler.update()
                if scaler.get_scale()>=previous_scale:
                    sched.step();ema.update(model)
                loss_sum+=float(loss.detach())
                if time.monotonic()-tick>1 or batch_index+1==n_it:
                    save_json(run/'progress.json',{'status':'training','task':name,'epoch':ep+1,'epochs':epochs,
                        'batch':batch_index+1,'batches':n_it,'percent_task':100*(ep+(batch_index+1)/n_it)/epochs,
                        'percent_model':100*((0 if name=='det' else epochs)+ep+(batch_index+1)/n_it)/(2*epochs),
                        'loss':loss_sum/(batch_index+1),'updated':time.time()});tick=time.monotonic()
            # Validation must not advance the next epoch's augmentation/sampler RNG.
            rng=capture_rng(); metrics=val_fn(ema.ema);metrics.update(epoch=ep+1,loss=loss_sum/n_it,lr=opt.param_groups[0]['lr'])
            selected=(ep+1)%interval==0 or ep+1==epochs
            if selected:
                scores=validation(name,ema.ema);metrics['whole_plate']=scores
                key=[-scores['CER'],scores['ACC']]
                if best is None or tuple(key)>tuple(best):
                    best=key;bad=0
                    best_payload={'model':{k:v.detach().cpu().clone() for k,v in ema.ema.state_dict().items()},'cfg':source_cfg,'metrics':copy.deepcopy(metrics)}
                    atomic_torch_save(best_payload,best_path)
                else:bad+=1
                atomic_torch_save({'model':ema.ema.state_dict(),'cfg':source_cfg,'metrics':metrics},Path(source.OUT_DIR)/f'{name}_epoch_{ep+1:03d}.pth')
            hist.append(metrics);restore_rng(rng)
            atomic_torch_save({'model':model.state_dict(),'ema':ema.ema.state_dict(),'ema_n':ema.n,
                'opt':opt.state_dict(),'sched':sched.state_dict(),'scaler':scaler.state_dict(),
                'epoch':ep,'best':best,'bad':bad,'hist':hist,'cfg':source_cfg,'research_cfg':full_cfg,'rng':rng,'best_checkpoint':best_payload},last)
            save_json(run/f'{name}_history.json',hist)
            print('RESEARCH_EPOCH',name,ep+1,json.dumps(metrics),f'seconds={time.monotonic()-t0:.1f}',flush=True)
        if ema.n==0:raise RuntimeError('CUDA preflight/training performed no successful optimizer updates')
        return hist
    return loop


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--task',choices=['det','rec'],required=True);p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    import numpy as np
    import cv2
    import torch
    import ocr.train_torch as native
    from ocr.config import load_config,save_json
    from scripts.training_memory_preflight import check,configure_training_cpu
    from scripts.vietlpr_research_runtime import ordered_quad
    check();configure_training_cpu();cfg=load_config(args.config)
    if not torch.cuda.is_available():raise RuntimeError('Research requires the RTX GPU')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    # Seeded runs are reproducible in configuration; CUDA CTC may still have numerical nondeterminism.
    original=native.v2_source
    def patched(config,device):
        source=original(config,device)
        crop=source.crop_for_rec
        source.crop_for_rec=lambda im,q:crop(im,ordered_quad(q))
        postprocess=source.det_postprocess
        def ordered_postprocess(*args,**kwargs):
            result=[]
            for quad,score in postprocess(*args,**kwargs):
                try:result.append((ordered_quad(quad),score))
                except ValueError:continue
            return result
        source.det_postprocess=ordered_postprocess
        validation=EndToEndValidation(source,config)
        source.train_model=research_loop(source,config,config['research']['selection_interval'],validation)
        return source
    native.v2_source=patched
    original_builder=native.build_model
    def paired_builder(config,task):
        # Detector creation for REC crop caching must not change REC initialization across FPN ablations.
        torch.manual_seed(config['seed']+(10000 if task=='rec' else 0))
        return original_builder(config,task)
    native.build_model=paired_builder
    save_json(Path(cfg['run_dir'])/'environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,
        'device':torch.cuda.get_device_name(),'cudnn_deterministic':True,'cudnn_benchmark':False,
        'float32_tf32_allowed':False,
        'seed':cfg['seed'],'cuda_ctc_bitwise_determinism_guaranteed':False})
    if bool(cfg['research']['smoke']) != args.smoke:raise ValueError('Smoke configuration/command mismatch')
    try:native.train(cfg,args.task,device='cuda',resume=True,limit=64 if args.smoke else None)
    finally:native.v2_source=original;native.build_model=original_builder
    save_json(Path(cfg['run_dir'])/f'{args.task}_complete.json',{'status':'complete','task':args.task})


if __name__=='__main__':main()
