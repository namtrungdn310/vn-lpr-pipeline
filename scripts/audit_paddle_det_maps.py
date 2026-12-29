"""Diagnose DET map confidence on fixed validation errors and controls."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def main():
    import cv2,numpy as np,psutil
    from ocr.paddle_suite_runtime import PaddlePipeline
    from ocr.data import read_split,image
    from ocr.config import save_json
    from third_party.PaddleOCR_suite.processors import DBPostProcess
    psutil.Process().cpu_affinity([0,2,4,6]);cv2.setNumThreads(1)
    base=ROOT/'runs/ocr_vnlp/PP-OCRv4_mobile';runtime=json.loads((base/'onnx/runtime.json').read_text())
    engine=PaddlePipeline(base,runtime['resize'],4,postprocess=runtime['postprocess'],drop_score=runtime['drop_score'])
    rows=read_split(ROOT/'data/prepared/vn-plate-dataset_vnlp','val','det')
    out=ROOT/'runs/ocr_vnlp/audits/paddle_fairness/PP-OCRv4_mobile/det_maps';out.mkdir(exist_ok=True)
    results=[]
    for i in [0,26,36,59,71,91,111,153,180,292,309,343,457,671]:
        row=rows[i];pix=image(row['path']);raw,shapes=engine.detect_raw(pix);prob=raw[0][0,0];h,w=prob.shape
        np.savez_compressed(out/f'{i}.npz',prob=prob,shapes=shapes,image_shape=np.int32(pix.shape))
        gt=[]
        for text,quad in zip(row['texts'],row['boxes']):
            scaled=quad*np.float32([w/pix.shape[1],h/pix.shape[0]])
            center=scaled.mean(0);shrunk=(scaled-center)*.6+center
            mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.int32(shrunk)],1);values=prob[mask>0]
            gt.append({'text':text,'mean_inner':float(values.mean()),'max_inner':float(values.max()),'fraction_above_03':float((values>.3).mean())})
        detections=[]
        for threshold in [.1,.2,.3,.5]:
            for box_threshold in [.3,.45,.6]:
                settings={**engine.postprocess,'thresh':threshold,'box_thresh':box_threshold}
                boxes,_=DBPostProcess(**settings)(raw,shapes)
                detections.append({'thresh':threshold,'box_thresh':box_threshold,'boxes':[b.tolist() for b in boxes[0]]})
        results.append({'index':i,'relative':row['relative'],'gt':gt,'detections':detections});save_json(out/'map_confidence.json',results)
        print('DET_MAP',i,json.dumps(gt),flush=True)


if __name__=='__main__':main()
