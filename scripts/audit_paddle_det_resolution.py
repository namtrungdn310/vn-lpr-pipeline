"""Validation-only bounded DET resolution audit using existing FP32 checkpoints."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='PP-OCRv4_mobile');p.add_argument('--limit',type=int,default=300);a=p.parse_args()
    import cv2,numpy as np,psutil
    from ocr.config import save_json
    from ocr.data import image,read_split
    from ocr.metrics import normalize,text_scores
    from ocr.paddle_suite_runtime import PaddlePipeline,session
    from third_party.PaddleOCR_suite.processors import DBPostProcess,SortQuadBoxes
    psutil.Process().cpu_affinity([0,2,4,6]);cv2.setNumThreads(1)
    base=ROOT/'runs/ocr_vnlp'/a.model;settings=json.loads((base/'onnx/runtime.json').read_text())
    initial=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/a.model/'initial_1/attempt_0'/a.model
    out=ROOT/'runs/ocr_vnlp/audits/paddle_fairness'/a.model;out.mkdir(parents=True,exist_ok=True)
    rows=read_split(ROOT/'data/prepared/vn-plate-dataset_vnlp','val','det')
    if a.limit:rows=rows[:a.limit]
    records=[]
    for side in [640,960,320]:
        resize={'limit_side_len':side,'limit_type':'max','max_side_limit':4000}
        engine=PaddlePipeline(base,resize,4,postprocess=settings.get('postprocess'),drop_score=settings.get('drop_score',0))
        recs={'published':engine.rec,'finetuned':session(initial/'onnx/rec.onnx',4)}
        predictions={key:[] for key in recs}
        for i,row in enumerate(rows):
            pixels=image(row['path']);raw,shapes=engine.detect_raw(pixels);boxes,_=DBPostProcess(**engine.postprocess)(raw,shapes);boxes=engine.sort(boxes[0])
            lines={key:[] for key in recs}
            for box in boxes:
                crop=engine.cropper.get_minarea_rect_crop(pixels,box);data=engine.pre.rec_input(crop)
                for key,rec in recs.items():
                    output=rec.run(None,{rec.get_inputs()[0].name:data})[0];text,confidence=engine.pre.decoder([output])
                    if confidence[0]>=engine.drop_score:lines[key].append(text[0])
            for key in recs:predictions[key].append(normalize(''.join(lines[key])))
            if i%50==0:
                save_json(out/'resolution_progress.json',{'side':side,'image':i,'images':len(rows),'time':time.time()});print('RESOLUTION',side,i,len(rows),flush=True)
        for key,values in predictions.items():
            record={'resize':resize,'rec_candidate':key,'scores':text_scores(values,[r['text'] for r in rows]),'selection_split':'val','test_used':False,
                'errors':[{'relative':r['relative'],'reference':r['text'],'prediction':pred} for r,pred in zip(rows,values) if pred!=r['text']]}
            records.append(record);print('RESOLUTION_RESULT',side,key,json.dumps(record['scores']),flush=True)
        save_json(out/'resolution_audit.json',records)


if __name__=='__main__':main()
