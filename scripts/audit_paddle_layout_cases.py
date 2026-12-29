"""Diagnostic-only row fallback on cached validation error cases."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def main():
    import cv2,psutil
    from scripts.plate_row_layout import propose_rows
    from ocr.paddle_suite_runtime import Preprocessor,session
    from ocr.data import image,read_split
    from ocr.metrics import normalize
    from ocr.config import save_json
    psutil.Process().cpu_affinity([0,2,4,6]);cv2.setNumThreads(1)
    base=ROOT/'runs/ocr_vnlp/PP-OCRv4_mobile';runtime=json.loads((base/'onnx/runtime.json').read_text());pre=Preprocessor(base,runtime['resize'])
    initial=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f/PP-OCRv4_mobile/initial_1/attempt_0/PP-OCRv4_mobile'
    engines={'published':session(base/'onnx/rec.onnx',4),'finetuned':session(initial/'onnx/rec.onnx',4)}
    rows=read_split(ROOT/'data/prepared/vn-plate-dataset_vnlp','val','det');result=[]
    for i in [0,26,36,59,71,91,111,153,180,292,309,343,457,671]:
        row=rows[i];pixels=image(row['path']);strips=propose_rows(pixels);decoded={}
        for key,engine in engines.items():
            lines=[]
            for strip in strips:
                data=pre.rec_input(strip);output=engine.run(None,{engine.get_inputs()[0].name:data})[0];text,score=pre.decoder([output]);lines.append({'text':normalize(text[0]),'confidence':float(score[0])})
            decoded[key]=lines
        record={'index':i,'reference':row['text'],'proposed_rows':len(strips),'decoded':decoded};result.append(record);print('LAYOUT_CASE',json.dumps(record),flush=True)
    save_json(ROOT/'runs/ocr_vnlp/audits/paddle_fairness/PP-OCRv4_mobile/layout_case_diagnosis.json',result)


if __name__=='__main__':main()
