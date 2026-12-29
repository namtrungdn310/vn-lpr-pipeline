"""Inspect deploy-vs-GT geometry on validation, preserving the trained models."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=300);p.add_argument('--model',default='PP-OCRv4_mobile');a=p.parse_args()
    import cv2,numpy as np,psutil
    from PIL import Image,ImageDraw
    from ocr.config import save_json
    from ocr.data import image,read_split,order_quad
    from ocr.metrics import normalize,text_scores
    from ocr.paddle_suite_runtime import PaddlePipeline,Preprocessor,session
    from third_party.PaddleOCR_suite.processors import DBPostProcess
    from scripts.audit_paddle_rec_alignment import native_eval_input
    psutil.Process().cpu_affinity([8,10]);cv2.setNumThreads(1)
    base=ROOT/'runs/ocr_vnlp'/a.model
    import shutil
    for task in ['det','rec']:
        target=base/'source'/task/'inference.yml';target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(base/'onnx'/f'{task}.yml',target)
    runtime=json.loads((base/'onnx/runtime.json').read_text())
    engine=PaddlePipeline(base,runtime['resize'],2,postprocess=runtime.get('postprocess'),drop_score=runtime.get('drop_score',0))
    trial=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/a.model/'initial_1/attempt_0'/a.model
    trained=session(trial/'onnx/rec.onnx',2)
    recognizers={'published':engine.rec,'finetuned':trained}
    out=ROOT/'runs/ocr_vnlp/audits/paddle_fairness'/a.model;out.mkdir(parents=True,exist_ok=True)
    rows=read_split(ROOT/'data/prepared/vn-plate-dataset_vnlp','val','det')
    if a.limit:rows=rows[:a.limit]
    predictions={};errors=[];panels=[];records=[]
    for model in recognizers:
        for geometry in ['minarea','quad']:
            for resize in ['dynamic','fixed']:
                predictions[f'{model}_{geometry}_{resize}']=[]
    for i,row in enumerate(rows):
        pix=image(row['path']);raw,shapes=engine.detect_raw(pix)
        boxes,confidence=DBPostProcess(**engine.postprocess)(raw,shapes);boxes=engine.sort(boxes[0])
        lines={k:[] for k in predictions};full_lines={k:[] for k in predictions}
        for box in boxes:
            crops={'minarea':engine.cropper.get_minarea_rect_crop(pix,box),
                   'quad':engine.cropper.get_rotate_crop_image(pix,order_quad(box))}
            for geometry,crop in crops.items():
                for resize in ['dynamic','fixed']:
                    data=engine.pre.rec_input(crop) if resize=='dynamic' else native_eval_input(crop,engine.pre.rec_resize.rec_image_shape)
                    for model,rec in recognizers.items():
                        output=rec.run(None,{rec.get_inputs()[0].name:data})[0];text,score=engine.pre.decoder([output]);key=f'{model}_{geometry}_{resize}'
                        full_lines[key].append({'text':normalize(text[0]),'confidence':float(score[0])})
                        if score[0]>=engine.drop_score:lines[key].append(text[0])
        for key in predictions:predictions[key].append(normalize(''.join(lines[key])))
        baseline=predictions['published_minarea_dynamic'][-1]
        record={'relative':row['relative'],'reference':row['text'],'gt_lines':len(row['boxes']),'det_lines':len(boxes),
            'boxes':[b.tolist() for b in boxes],'predictions':{k:predictions[k][-1] for k in predictions},'line_predictions':full_lines}
        records.append(record)
        if baseline!=row['text']:
            errors.append(record)
            panel=Image.new('RGB',(500,270),'white');draw=ImageDraw.Draw(panel)
            display=pix.copy()
            for q in row['boxes']:cv2.polylines(display,[np.int32(q)],True,(0,180,0),1)
            for q in boxes:cv2.polylines(display,[np.int32(q)],True,(0,0,255),1)
            thumbnail=Image.fromarray(cv2.cvtColor(display,cv2.COLOR_BGR2RGB));thumbnail.thumbnail((490,165));panel.paste(thumbnail,(5,5))
            draw.text((5,175),f"#{i} GT {row['text']} | baseline {baseline}",fill='black')
            draw.text((5,193),f"quad fixed: {record['predictions']['finetuned_quad_fixed']}",fill='black')
            draw.text((5,211),f"GT lines {len(row['boxes'])}; DET lines {len(boxes)}",fill='black')
            for j,item in enumerate(full_lines['published_minarea_dynamic'][:2]):draw.text((5,230+j*16),f"{item['text']} ({item['confidence']:.3f})",fill='black')
            panels.append(panel)
        if i%50==0:
            save_json(out/'geometry_progress.json',{'image':i,'images':len(rows),'time':time.time()});print('GEOMETRY_AUDIT',i,len(rows),flush=True)
    references=[r['text'] for r in rows]
    scores={key:text_scores(value,references) for key,value in predictions.items()}
    report={'selection_split':'val','test_used':False,'samples':len(rows),'scores':scores,'errors':errors,
        'interpretation':'GT boxes only drawn for diagnosis; all reported predictions use image-only DET output.'}
    save_json(out/'geometry_audit.json',report);save_json(out/'geometry_predictions.json',records)
    if panels:
        montage=Image.new('RGB',(1000,270*((len(panels)+1)//2)),(32,32,32))
        for i,panel in enumerate(panels):montage.paste(panel,((i%2)*500,(i//2)*270))
        montage.save(out/'geometry_errors.png')
    print('GEOMETRY_RESULT',json.dumps(scores),flush=True)


if __name__=='__main__':main()
