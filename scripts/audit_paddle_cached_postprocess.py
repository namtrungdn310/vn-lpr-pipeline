"""Diagnose postprocessing using cached validation maps; never use GT for inference."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--score-mode',choices=['fast','slow'],default='fast');args=parser.parse_args()
    import cv2,numpy as np,psutil,itertools
    from ocr.paddle_suite_runtime import Preprocessor,session
    from ocr.data import image,read_split
    from ocr.metrics import normalize,text_scores
    from ocr.config import save_json
    from third_party.PaddleOCR_suite.processors import DBPostProcess,CropByPolys,SortQuadBoxes
    psutil.Process().cpu_affinity([0,2,4,6]);cv2.setNumThreads(1)
    base=ROOT/'runs/ocr_vnlp/PP-OCRv4_mobile';runtime=json.loads((base/'onnx/runtime.json').read_text())
    pre=Preprocessor(base,runtime['resize']);cropper=CropByPolys();sort=SortQuadBoxes()
    trial=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f/PP-OCRv4_mobile/initial_1/attempt_0/PP-OCRv4_mobile'
    recs={'published':session(base/'onnx/rec.onnx',4),'finetuned':session(trial/'onnx/rec.onnx',4)}
    out=ROOT/'runs/ocr_vnlp/audits/paddle_fairness/PP-OCRv4_mobile';cache=out/'det_maps'
    source=read_split(ROOT/'data/prepared/vn-plate-dataset_vnlp','val','det');indices=[int(p.stem) for p in cache.glob('*.npz')];indices.sort()
    configs=list(itertools.product([.1,.3,.5,.7],[1.0,1.5,2.0],[.3,.45,.6],[0.,.5]))
    predictions={(model,*c):[] for model in recs for c in configs};refs=[]
    for index in indices:
        row=source[index];pix=image(row['path']);ref=row['text'];refs.append(ref);data=np.load(cache/f'{index}.npz');raw=[data['prob'][None,None]];shapes=data['shapes'];decoded={}
        for thresh,unclip in itertools.product([.1,.3,.5,.7],[1.,1.5,2.]):
            post={**runtime['postprocess'],'thresh':thresh,'box_thresh':.3,'unclip_ratio':unclip,'score_mode':args.score_mode}
            boxes,scores=DBPostProcess(**post)(raw,shapes)
            by_quad={tuple(q.flatten()):s for q,s in zip(boxes[0],scores[0])}
            ordered=sort(boxes[0])
            for q in ordered:
                key=tuple(q.flatten())
                if key not in decoded:
                    crop=cropper.get_minarea_rect_crop(pix,q);x=pre.rec_input(crop);texts={}
                    for model,rec in recs.items():
                        output=rec.run(None,{rec.get_inputs()[0].name:x})[0];text,confidence=pre.decoder([output]);texts[model]=(normalize(text[0]),float(confidence[0]))
                    decoded[key]=texts
            for box_threshold,drop in itertools.product([.3,.45,.6],[0.,.5]):
                for model in recs:
                    text=''.join(decoded[tuple(q.flatten())][model][0] for q in ordered if by_quad[tuple(q.flatten())]>=box_threshold and decoded[tuple(q.flatten())][model][1]>=drop)
                    predictions[(model,thresh,unclip,box_threshold,drop)].append(text)
        print('POSTPROCESS_CASE',index,'unique_crops',len(decoded),flush=True)
    results=[]
    for (model,thresh,unclip,box,drop),values in predictions.items():
        results.append({'rec_candidate':model,'postprocess':{**runtime['postprocess'],'thresh':thresh,'unclip_ratio':unclip,'box_thresh':box,'score_mode':args.score_mode},'drop_score':drop,
            'scores':text_scores(values,refs),'predictions':values})
    results.sort(key=lambda r:(r['scores']['CER'],-r['scores']['ACC']))
    save_json(out/f'cached_postprocess_{args.score_mode}_diagnosis.json',{'diagnostic_subset_only':True,'not_a_publishable_full_val_score':True,'indices':indices,'references':refs,'results':results})
    for r in results[:12]:print('POSTPROCESS_RESULT',json.dumps({k:v for k,v in r.items() if k!='predictions'}),flush=True)


if __name__=='__main__':main()
