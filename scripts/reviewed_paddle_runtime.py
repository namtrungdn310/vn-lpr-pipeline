"""Versioned image-only layout rescue for existing Paddle DET+REC weights."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from ocr.metrics import normalize
from ocr.paddle_suite_runtime import PaddlePipeline
from scripts.plate_row_layout import propose_rows


def source_hashes():
    return {'runtime_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'layout_sha256':hashlib.sha256(Path(__file__).with_name('plate_row_layout.py').read_bytes()).hexdigest()}


class ReviewedPaddlePipeline(PaddlePipeline):
    def __init__(self,directory,resize,threads,postprocess=None,drop_score=0.,layout_rescue=True):
        super().__init__(directory,resize,threads,postprocess=postprocess,drop_score=drop_score)
        self.layout_rescue=layout_rescue

    def decode(self,pixels):
        inputs=self.pre.rec_input(pixels)
        output=self.rec.run(None,{self.rec.get_inputs()[0].name:inputs})[0]
        if not np.isfinite(output).all():raise ValueError('Nonfinite recognition output')
        text,confidence=self.pre.decoder([output]);return normalize(text[0]),float(confidence[0])

    def recognize(self,pixels,raw):
        from third_party.PaddleOCR_suite.processors import DBPostProcess
        outputs,shapes=raw;boxes,_=DBPostProcess(**self.postprocess)(outputs,shapes);boxes=self.sort(boxes[0])
        lines=[];confidences=[]
        for box in boxes:
            crop=self.cropper.get_minarea_rect_crop(pixels,box)
            if not crop.size:continue
            text,score=self.decode(crop)
            if score>=self.drop_score and text:lines.append(text);confidences.append(score)
        origin='det';native_text=normalize(''.join(lines))
        if self.layout_rescue:
            strips=propose_rows(pixels)
            if len(strips)==2:
                alternate=[self.decode(strip) for strip in strips]
                usable=all(len(text)>=2 and score>=max(.5,self.drop_score) for text,score in alternate)
                native_valid=sum(len(text)>=2 for text in lines)
                if usable and (native_valid<2 or np.mean([c for t,c in alternate])>np.mean(confidences or [0.])):
                    lines=[t for t,c in alternate];confidences=[c for t,c in alternate];origin='image_rows'
            elif not lines or np.mean(confidences)<.8:
                text,score=self.decode(pixels)
                if len(text)>=2 and score>=max(.5,self.drop_score) and score>np.mean(confidences or [0.]):
                    lines=[text];confidences=[score];origin='image_full'
        return {'text':normalize(''.join(lines)),'lines':lines,'confidence':float(np.mean(confidences or [0.])),
            'boxes':np.asarray(boxes).tolist(),'source':origin,'native_text':native_text}


def pipeline_from_directory(base,threads=4):
    base=Path(base);runtime=json.loads((base/'onnx/runtime.json').read_text(encoding='utf-8'))
    expected=runtime['inference_review']['source_hashes']
    if expected!=source_hashes():raise ValueError('Reviewed Paddle runtime/layout code changed')
    for task in ['det','rec']:
        target=base/'source'/task/'inference.yml';target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(base/'onnx'/f'{task}.yml',target)
    return ReviewedPaddlePipeline(base,runtime['resize'],threads,postprocess=runtime.get('postprocess'),
        drop_score=runtime.get('drop_score',0.),layout_rescue=runtime['inference_review']['layout_rescue'])


def install():
    from ocr.adaptation import runtime
    if getattr(runtime.pipeline_from_directory,'_paddle_review_dispatch',False):return
    original=runtime.pipeline_from_directory
    def dispatch(base,threads=4):
        value=json.loads((Path(base)/'onnx/runtime.json').read_text(encoding='utf-8'))
        if value['family']=='paddle_reviewed':return pipeline_from_directory(base,threads)
        return original(base,threads)
    dispatch._paddle_review_dispatch=True;runtime.pipeline_from_directory=dispatch
