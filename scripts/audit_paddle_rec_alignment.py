"""Validation-only check of REC train/eval and deployment alignment; no test access."""
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def native_eval_input(pixels,shape):
    import cv2
    import numpy as np
    import math
    channels,height,width=shape;h,w=pixels.shape[:2]
    resized_width=min(width,math.ceil(height*w/h))
    resized=cv2.resize(pixels,(resized_width,height)).astype(np.float32).transpose(2,0,1)/255.
    resized=(resized-.5)/.5
    result=np.zeros((channels,height,width),np.float32);result[:,:,:resized_width]=resized
    return result[None]


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--model',default='PP-OCRv4_mobile');p.add_argument('--limit',type=int);a=p.parse_args()
    import cv2,numpy as np,psutil
    from ocr.config import save_json
    from ocr.data import image,read_split
    from ocr.metrics import normalize,text_scores
    from ocr.paddle_suite_runtime import Preprocessor,session
    psutil.Process().cpu_affinity([8,10]);cv2.setNumThreads(1)
    root=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/a.model
    out=ROOT/'runs/ocr_vnlp/audits/paddle_fairness'/a.model;out.mkdir(parents=True,exist_ok=True)
    rows=read_split(ROOT/'data/prepared/vn-plate-dataset_vnlp','val','rec')
    if a.limit:rows=rows[:a.limit]
    pixels=[image(r['path']) for r in rows];references=[r['text'] for r in rows]
    all_results=[]
    for candidate in ['initial_1','epoch0']:
        folder=root/candidate/'attempt_0'/a.model
        if not (folder/'onnx/rec.onnx').exists():continue
        pre=Preprocessor(folder,{'limit_side_len':736,'limit_type':'min','max_side_limit':4000})
        engine=session(folder/'onnx/rec.onnx',2);shape=pre.rec_resize.rec_image_shape
        predictions={mode:[] for mode in ['current_dynamic','native_eval_fixed']}
        for i,pix in enumerate(pixels):
            for mode in predictions:
                data=pre.rec_input(pix) if mode=='current_dynamic' else native_eval_input(pix,shape)
                output=engine.run(None,{engine.get_inputs()[0].name:data})[0]
                if not np.isfinite(output).all():raise ValueError('Nonfinite REC output')
                texts,confidence=pre.decoder([output]);predictions[mode].append(normalize(texts[0]))
            if i%200==0:
                save_json(out/'rec_alignment_progress.json',{'candidate':candidate,'image':i,'images':len(rows),'time':time.time()})
                print('REC_AUDIT',candidate,i,len(rows),flush=True)
        for mode,pred in predictions.items():
            result={'candidate':candidate,'mode':mode,'scores':text_scores(pred,references),'selection_split':'val','test_used':False,'gt_line_crops_diagnostic_only':True,
                'errors':[{'relative':r['relative'],'reference':r['text'],'prediction':p,'shape':list(im.shape)} for r,p,im in zip(rows,pred,pixels) if r['text']!=p]}
            all_results.append(result);print('REC_AUDIT_RESULT',candidate,mode,json.dumps(result['scores']),flush=True)
        save_json(out/'rec_alignment.json',all_results)


if __name__=='__main__':main()
