"""Train-derived line filtering and native/rescue consensus for Paddle OCR."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from ocr.metrics import normalize
from scripts.reviewed_paddle_runtime import ReviewedPaddlePipeline,source_hashes

ROOT=Path(__file__).resolve().parents[1]
POLICY=ROOT/'configs/ocr/paddle_row_refinement.json'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refine_result(result,native_lines,native_confidence,rule):
    native_text=normalize(''.join(native_lines))
    if native_text!=result['native_text']:raise ValueError('Native line trace disagrees with pipeline')
    retain_native=(result['source']=='det' or (result['source']=='image_rows' and (
        result['confidence']<rule['minimum_row_confidence'] or (
        len(native_text)>=rule['native_complete_min_characters'] and native_confidence>result['confidence']))))
    output=copy.deepcopy(result)
    if retain_native:
        lines=[t for t in native_lines if len(t)>=rule['minimum_native_line_characters']]
        output.update(text=normalize(''.join(lines)),lines=lines,source='native_refined',
            suppressed_native_lines=[t for t in native_lines if len(t)<rule['minimum_native_line_characters']],
            alternative_text=result['text'],native_confidence=float(native_confidence))
        output.pop('confidence',None)
    return output


class CountNativeCrops:
    def __init__(self,inner,owner):self.inner=inner;self.owner=owner
    def get_minarea_rect_crop(self,pixels,box):
        crop=self.inner.get_minarea_rect_crop(pixels,box)
        if crop.size:self.owner.native_crop_count+=1
        return crop


class RefinedPipeline(ReviewedPaddlePipeline):
    def __init__(self,*args,rule,**kwargs):
        super().__init__(*args,**kwargs);self.rule=rule;self.records=[];self.native_crop_count=0
        self.cropper=CountNativeCrops(self.cropper,self)

    def decode(self,pixels):
        decoded=super().decode(pixels);self.records.append(decoded);return decoded

    def recognize(self,pixels,raw):
        self.records=[];self.native_crop_count=0
        original=super().recognize(pixels,raw)
        accepted=[(t,c) for t,c in self.records[:self.native_crop_count] if t and c>=self.drop_score]
        lines=[t for t,c in accepted];confidence=float(np.mean([c for t,c in accepted] or [0.]))
        self.original_output=original;self.native_lines=lines;self.native_confidence=confidence
        return refine_result(original,lines,confidence,self.rule)


def pipeline_from_directory(base,threads=4):
    base=Path(base);runtime=json.loads((base/'onnx/runtime.json').read_text(encoding='utf-8'));review=runtime['row_refinement']
    if review['source_sha256']!=digest(__file__) or review['policy_sha256']!=digest(POLICY):
        raise ValueError('Paddle row refinement source/policy changed')
    if runtime.get('inference_review',{}).get('source_hashes',source_hashes())!=source_hashes():
        raise ValueError('Parent reviewed runtime changed')
    for task in ['det','rec']:
        target=base/'source'/task/'inference.yml';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base/'onnx'/f'{task}.yml',target)
    return RefinedPipeline(base,runtime['resize'],threads,postprocess=runtime.get('postprocess'),
        drop_score=runtime.get('drop_score',0.),layout_rescue=runtime.get('inference_review',{}).get('layout_rescue',False),rule=review['rule'])


def install():
    from ocr.adaptation import runtime
    from scripts.paddle_guarded_runtime import install as install_guarded
    if getattr(runtime.pipeline_from_directory,'_row_refined_dispatch',False):return
    install_guarded();original=runtime.pipeline_from_directory
    def dispatch(base,threads=4):
        value=json.loads((Path(base)/'onnx/runtime.json').read_text(encoding='utf-8'))
        if value['family']=='paddle_refined':return pipeline_from_directory(base,threads)
        return original(base,threads)
    dispatch._row_refined_dispatch=True;runtime.pipeline_from_directory=dispatch
