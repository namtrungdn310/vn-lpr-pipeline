"""Versioned, label-free inference options for the final two-model review."""
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    from scripts.paddle_native_rows_runtime import source_hashes
    return {**source_hashes(),'tail_runtime':sha(__file__),
        'ctc_beam':sha(ROOT/'scripts/pp6_research_runtime.py'),
        'pipeline_factory':sha(ROOT/'scripts/pp6_inference_research.py'),
        'lpr_preprocessing':sha(ROOT/'ocr/adaptation/quality_preprocessing.py'),
        'processors':sha(ROOT/'third_party/PaddleOCR_suite/processors.py')}


def lpr_data(pixels,runtime,recipe):
    from ocr.adaptation.quality_preprocessing import lprnet_input
    mode=recipe['input_mode'];h,w=pixels.shape[:2]
    if mode=='trim3':
        dy,dx=max(1,round(h*.03)),max(1,round(w*.03))
        if h>2*dy+4 and w>2*dx+4:pixels=pixels[dy:h-dy,dx:w-dx]
    elif mode=='pad3':
        color=np.median(pixels.reshape(-1,3),axis=0).tolist()
        dy,dx=max(1,round(h*.03)),max(1,round(w*.03))
        pixels=cv2.copyMakeBorder(pixels,dy,dy,dx,dx,cv2.BORDER_CONSTANT,value=color)
    elif mode not in ('trained','raw'):raise ValueError('Unknown LPRNet input mode')
    variant=runtime if mode!='raw' else {**runtime,'preprocessing':None}
    return lprnet_input(pixels,variant)


def lpr_decode(output,chars,decoder):
    from ocr.public_vn_runtime import decode_lprnet
    from ocr.metrics import normalize
    if not np.isfinite(output).all():raise ValueError('Nonfinite LPRNet logits')
    if decoder=='greedy':return normalize(decode_lprnet(output,chars))
    if decoder!='beam5':raise ValueError('Unknown LPRNet decoder')
    from scripts.pp6_research_runtime import ctc_prefix_beam
    logits=np.asarray(output[0].T,dtype=np.float64)
    logits-=logits.max(axis=1,keepdims=True);p=np.exp(logits);p/=p.sum(axis=1,keepdims=True)
    # Native LPRNet blank is last; the shared grammar-free beam takes blank 0.
    p=np.concatenate([p[:,-1:],p[:,:-1]],axis=1)
    labels=ctc_prefix_beam(p,5,8)
    return normalize(''.join(chars[i-1] for i in labels))


def configure_tiny(recipe,registry,det,rec):
    from ocr.paddle_suite_runtime import Preprocessor
    from scripts.paddle_native_rows_runtime import configure_rec_input
    if recipe['style']=='native':
        from scripts.pp6_inference_research import make_pipeline
        return make_pipeline({**recipe,'unclip_ratio':recipe['unclip_ratio'],'decoder':'greedy'},registry,det,rec)
    if recipe['style']!='guarded':raise ValueError('Unknown Tiny pipeline style')
    from scripts.reviewed_paddle_runtime import ReviewedPaddlePipeline
    from scripts.paddle_guarded_runtime import guard_result
    from third_party.PaddleOCR_suite.processors import CropByPolys,SortQuadBoxes
    from scripts.pp6_research_runtime import DirectQuadCrop
    baseline=json.loads((Path(registry['guarded']['folder'])/'onnx/runtime.json').read_text(encoding='utf-8'))
    inner=object.__new__(ReviewedPaddlePipeline)
    inner.pre=Preprocessor(registry[recipe['rec']]['folder'],recipe['resize'])
    configure_rec_input(inner.pre,recipe['rec_input_mode']);inner.det=det;inner.rec=rec
    inner.postprocess={**baseline['postprocess'],'unclip_ratio':recipe['unclip_ratio']}
    inner.drop_score=baseline['drop_score'];inner.layout_rescue=True
    inner.cropper=DirectQuadCrop() if recipe['crop_geometry']=='native_quad' else CropByPolys()
    inner.sort=SortQuadBoxes()
    class Guard:
        def detect_raw(self,pixels):return inner.detect_raw(pixels)
        def recognize(self,pixels,raw):return guard_result(inner.recognize(pixels,raw),baseline['confidence_guard']['minimum_row_confidence'])
        def __call__(self,pixels):return self.recognize(pixels,self.detect_raw(pixels))
    return Guard()


def pipeline_from_directory(folder,threads=4):
    from ocr.paddle_suite_runtime import session
    from ocr.metrics import normalize
    folder=Path(folder);runtime=json.loads((folder/'onnx/runtime.json').read_text(encoding='utf-8'))
    review=runtime['tail_review']
    if review['source_hashes']!=sources():raise ValueError('Tail-review inference sources changed')
    recipe=review['recipe'];model=review['model']
    if model=='LPRNet_VN':
        engine=session(folder/'onnx/model.onnx',threads)
        def infer(pixels):
            data=lpr_data(pixels,runtime,recipe);output=engine.run(None,{engine.get_inputs()[0].name:data})[0]
            return {'text':lpr_decode(output,runtime['chars'],recipe['decoder'])}
        return infer
    if model!='PP-OCRv6_tiny':raise ValueError('Invalid tail-review model')
    for task in ['det','rec']:
        target=folder/'source'/task/'inference.yml';target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(folder/'onnx'/f'{task}.yml',target)
    registry={'baseline':{'folder':str(folder)},'guarded':{'folder':str(folder)},'local':{'folder':str(folder)}}
    local={**recipe,'det':'local','rec':'local'}
    return configure_tiny(local,registry,session(folder/'onnx/det.onnx',threads),session(folder/'onnx/rec.onnx',threads))


def install():
    from scripts.pp6_research_runtime import install as parent
    from ocr.adaptation import runtime
    parent()
    if getattr(runtime.pipeline_from_directory,'_tail_review',False):return
    original=runtime.pipeline_from_directory
    def dispatch(folder,threads=4):
        value=json.loads((Path(folder)/'onnx/runtime.json').read_text(encoding='utf-8'))
        return pipeline_from_directory(folder,threads) if value['family']=='vnlp_tail_review' else original(folder,threads)
    dispatch._tail_review=True;runtime.pipeline_from_directory=dispatch
