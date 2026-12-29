"""Versioned confidence gate around the immutable reviewed Paddle runtime."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
POLICY=ROOT/'configs/ocr/paddle_confidence_guard.json'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def guard_result(result,minimum_row_confidence):
    if result.get('source')!='image_rows' or result['confidence']>=minimum_row_confidence:
        return result
    guarded=copy.deepcopy(result)
    guarded.update(text=result['native_text'],lines=[result['native_text']] if result['native_text'] else [],
        source='native_after_confidence_guard',alternative_text=result['text'],
        alternative_confidence=result['confidence'])
    # The retained trace has the alternate confidence, not the native confidence.
    guarded.pop('confidence',None)
    return guarded


class GuardedPipeline:
    def __init__(self,inner,threshold):self.inner=inner;self.threshold=threshold
    def __call__(self,pixels):return guard_result(self.inner(pixels),self.threshold)


def pipeline_from_directory(base,threads=4):
    from scripts.reviewed_paddle_runtime import pipeline_from_directory as reviewed
    runtime=json.loads((Path(base)/'onnx/runtime.json').read_text(encoding='utf-8'))
    guard=runtime['confidence_guard']
    if guard['source_sha256']!=digest(__file__) or guard['policy_sha256']!=digest(POLICY):
        raise ValueError('Paddle confidence guard code/policy changed')
    return GuardedPipeline(reviewed(base,threads),guard['minimum_row_confidence'])


def install():
    from ocr.adaptation import runtime
    from scripts.reviewed_paddle_runtime import install as install_reviewed
    if getattr(runtime.pipeline_from_directory,'_confidence_guard_dispatch',False):return
    install_reviewed();original=runtime.pipeline_from_directory
    def dispatch(base,threads=4):
        config=json.loads((Path(base)/'onnx/runtime.json').read_text(encoding='utf-8'))
        if config['family']=='paddle_guarded':return pipeline_from_directory(base,threads)
        return original(base,threads)
    dispatch._confidence_guard_dispatch=True;runtime.pipeline_from_directory=dispatch
