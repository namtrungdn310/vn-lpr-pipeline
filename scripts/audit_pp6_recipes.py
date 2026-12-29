"""Pilot existing PP6 REC checkpoints and native Eval resize with fixed row refinement."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def main():
    import cv2,numpy as np,psutil
    from ocr.config import save_json
    from ocr.data import image,read_split
    from ocr.metrics import text_scores
    from ocr.paddle_suite_runtime import Preprocessor,session
    from third_party.PaddleOCR_suite.processors import CropByPolys
    from scripts.paddle_refined_runtime import RefinedPipeline,CountNativeCrops,POLICY,digest
    from scripts.audit_paddle_rec_alignment import native_eval_input
    psutil.Process().cpu_affinity([8,10]);cv2.setNumThreads(1)
    study=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f/PP-OCRv6_small';out=ROOT/'runs/ocr_vnlp/audits/paddle_fairness/PP-OCRv6_small'
    current=json.loads((study/'component_result.json').read_text());folder=Path(current['folder']);runtime=json.loads((folder/'onnx/runtime.json').read_text());policy=json.loads(POLICY.read_text())
    rule={k:policy[k] for k in ['minimum_native_line_characters','native_complete_min_characters','minimum_row_confidence']}
    control=RefinedPipeline(folder,runtime['resize'],2,postprocess=runtime.get('postprocess'),drop_score=runtime.get('drop_score',0),layout_rescue=True,rule=rule)
    cache_key=digest(folder/'onnx/det.onnx')[:16]+'_'+hashlib.sha256(json.dumps(runtime['resize'],sort_keys=True).encode()).hexdigest()[:10]
    cache=study/'inference_cache'/cache_key
    variants=[];provenance=[]
    for candidate in ['epoch0','initial_1','initial_2']:
        donor=study/candidate/'attempt_0/PP-OCRv6_small';rec=session(donor/'onnx/rec.onnx',2)
        for mode in ['dynamic','native_eval_fixed']:
            pipeline=object.__new__(RefinedPipeline);pipeline.rule=rule;pipeline.records=[];pipeline.native_crop_count=0
            pipeline.pre=Preprocessor(donor,runtime['resize']);pipeline.det=control.det;pipeline.rec=rec
            if pipeline.pre.decoder.character!=control.pre.decoder.character:raise ValueError('REC dictionary differs')
            if mode=='native_eval_fixed':
                shape=copy.deepcopy(pipeline.pre.rec_resize.rec_image_shape)
                pipeline.pre.rec_input=lambda pixels,shape=shape:native_eval_input(pixels,shape)
            pipeline.postprocess=runtime.get('postprocess');pipeline.drop_score=runtime.get('drop_score',0);pipeline.layout_rescue=True
            pipeline.sort=control.sort;pipeline.cropper=CountNativeCrops(CropByPolys(),pipeline)
            key=candidate+'_'+mode;variants.append((key,pipeline));provenance.append({'name':key,'rec_sha256':digest(donor/'onnx/rec.onnx'),'source_folder':str(donor)})
    rows=read_split(ROOT/'data/prepared/vn-plate-dataset_vnlp','val','det');indices=random.Random(42).sample(range(len(rows)),128)
    identity={'pilot_samples':128,'seed':42,'source_frozen_sha256':digest(folder/'frozen.json'),'policy_sha256':digest(POLICY),
        'inference_code_sha256':digest(ROOT/'scripts/paddle_refined_runtime.py'),'audit_code_sha256':digest(__file__),'provenance':provenance,'selection_split':'val','test_used':False,'additional_training_trials':0}
    save_json(out/'rec_recipe_pilot_plan.json',identity);ledger={'rows':{}}
    for n,index in enumerate(indices):
        row=rows[index];pixels=image(row['path']);cached=cache/f'{index:05d}.npz'
        if cached.exists():
            with np.load(cached) as raw:outputs=([raw['prob']],raw['shapes'])
        else:outputs=control.detect_raw(pixels)
        results={name:pipeline.recognize(pixels,outputs)['text'] for name,pipeline in variants}
        ledger['rows'][str(index)]={'reference':row['text'],'relative':row['relative'],'predictions':results}
        if n%8==0 or n+1==len(indices):
            save_json(out/'rec_recipe_pilot_predictions.json',ledger)
            save_json(out/'rec_recipe_pilot_progress.json',{'completed':n+1,'total':len(indices),'updated':time.time()})
            print('PP6_RECIPE_PILOT',n+1,len(indices),flush=True)
    scores=[{'name':name,'scores':text_scores([ledger['rows'][str(i)]['predictions'][name] for i in indices],[rows[i]['text'] for i in indices])} for name,_ in variants]
    save_json(out/'rec_recipe_pilot_results.json',{'identity':identity,'scores':scores,'claim':'Pilot only; not a final validation or test score.'})
    print('PP6_RECIPE_PILOT_COMPLETE',json.dumps(scores),flush=True)


if __name__=='__main__':main()
