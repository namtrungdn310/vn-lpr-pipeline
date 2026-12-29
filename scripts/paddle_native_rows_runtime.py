"""Restore pinned native quad filtering, with versioned REC input and row rules."""
import hashlib
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np

from scripts.paddle_refined_runtime import RefinedPipeline

ROOT=Path(__file__).resolve().parents[1]
POLICY=ROOT/'configs/ocr/paddle_native_quad_review.json'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def filter_native_quads(boxes,image_shape,minimum=3):
    """Pinned predict_det.py order/clip/filter, applied at original-image scale."""
    height,width=image_shape[:2];retained=[]
    for value in boxes:
        points=np.asarray(value);rectangle=np.zeros((4,2),dtype=np.float32)
        sums=points.sum(axis=1);first,last=np.argmin(sums),np.argmax(sums)
        rectangle[0]=points[first];rectangle[2]=points[last]
        remaining=np.delete(points,(first,last),axis=0);differences=np.diff(remaining,axis=1)
        rectangle[1]=remaining[np.argmin(differences)];rectangle[3]=remaining[np.argmax(differences)]
        for point in rectangle:
            point[0]=int(min(max(point[0],0),width-1));point[1]=int(min(max(point[1],0),height-1))
        box_width=int(np.linalg.norm(rectangle[0]-rectangle[1]));box_height=int(np.linalg.norm(rectangle[0]-rectangle[3]))
        if box_width<=minimum or box_height<=minimum:continue
        retained.append(rectangle)
    return np.asarray(retained,dtype=np.float32).reshape(-1,4,2)


def configure_rec_input(pre,mode):
    if mode=='dynamic':return
    if mode!='native_eval_fixed':raise ValueError('Unknown REC input mode')
    channels,height,width=pre.rec_resize.rec_image_shape
    def fixed(pixels):
        h,w=pixels.shape[:2];resized_width=min(width,math.ceil(height*w/h))
        resized=cv2.resize(pixels,(resized_width,height)).astype(np.float32).transpose(2,0,1)/255.
        normalized=(resized-.5)/.5;result=np.zeros((channels,height,width),np.float32)
        result[:,:,:resized_width]=normalized;return np.ascontiguousarray(result[None])
    pre.rec_input=fixed


class NativeQuadSorter:
    def __init__(self,sorter,owner):self.sorter=sorter;self.owner=owner
    def __call__(self,boxes):
        return self.sorter(filter_native_quads(boxes,self.owner.image_shape,self.owner.rule['native_quad_min_size']))


class NativeRowsPipeline(RefinedPipeline):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.sort=NativeQuadSorter(self.sort,self)
        configure_rec_input(self.pre,self.rule['rec_input_mode'])
    def recognize(self,pixels,raw):
        self.image_shape=pixels.shape;return super().recognize(pixels,raw)


def source_hashes():
    from scripts.reviewed_paddle_runtime import source_hashes as parent_hashes
    return {**parent_hashes(),'native_rows_sha256':digest(__file__),
        'row_refinement_sha256':digest(ROOT/'scripts/paddle_refined_runtime.py')}


def pipeline_from_directory(base,threads=4):
    base=Path(base);runtime=json.loads((base/'onnx/runtime.json').read_text(encoding='utf-8'));review=runtime['native_quad_review']
    if review['source_hashes']!=source_hashes() or review['policy_sha256']!=digest(POLICY):raise ValueError('Native quad review source/policy changed')
    for task in ['det','rec']:
        target=base/'source'/task/'inference.yml';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base/'onnx'/f'{task}.yml',target)
    return NativeRowsPipeline(base,runtime['resize'],threads,postprocess=runtime.get('postprocess'),
        drop_score=runtime.get('drop_score',0.),layout_rescue=True,rule=review['rule'])


def install():
    from ocr.adaptation import runtime
    from scripts.paddle_refined_runtime import install as install_refined
    if getattr(runtime.pipeline_from_directory,'_native_quad_dispatch',False):return
    install_refined();original=runtime.pipeline_from_directory
    def dispatch(base,threads=4):
        value=json.loads((Path(base)/'onnx/runtime.json').read_text(encoding='utf-8'))
        if value['family']=='paddle_native_rows':return pipeline_from_directory(base,threads)
        return original(base,threads)
    dispatch._native_quad_dispatch=True;runtime.pipeline_from_directory=dispatch
