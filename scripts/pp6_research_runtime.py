"""Versioned crop and grammar-free CTC decoding options for PP6 research."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ocr.metrics import normalize
from scripts.paddle_native_rows_runtime import source_hashes as native_source_hashes

ROOT=Path(__file__).resolve().parents[1]
POLICY=ROOT/'configs/ocr/pp6_inference_research.json'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ctc_prefix_beam(probabilities,beam_width=5,top_symbols=8):
    """Sum CTC path probabilities, retaining a bounded number of label prefixes."""
    p=np.asarray(probabilities)
    if p.ndim!=2 or not np.isfinite(p).all() or p.min()<0 or p.max()>1.00001:
        raise ValueError('CTC beam search requires finite normalized probabilities')
    if not np.allclose(p.sum(axis=1),1.,rtol=1e-3,atol=1e-4):raise ValueError('CTC output is not normalized')
    negative=-math.inf;beams={(): (0.,negative)}
    def add(a,b):return float(np.logaddexp(a,b))
    for row in p:
        count=min(top_symbols,len(row));symbols=set(np.argpartition(row,-count)[-count:].tolist());symbols.add(0)
        following={}
        def update(prefix,blank=negative,nonblank=negative):
            old=following.get(prefix,(negative,negative));following[prefix]=(add(old[0],blank),add(old[1],nonblank))
        for prefix,(pb,pnb) in beams.items():
            total=add(pb,pnb)
            for symbol in sorted(symbols):
                value=float(row[symbol]);lp=math.log(value) if value>0 else negative
                if symbol==0:update(prefix,blank=total+lp)
                elif prefix and prefix[-1]==symbol:
                    update(prefix,nonblank=pnb+lp);update(prefix+(symbol,),nonblank=pb+lp)
                else:update(prefix+(symbol,),nonblank=total+lp)
        ordered=sorted(following.items(),key=lambda x:(-add(*x[1]),x[0]))[:beam_width];beams=dict(ordered)
    return max(beams,key=lambda key:add(*beams[key]))


def ctc_alignment_confidence(probabilities,labels):
    """Confidence at first label frames of the best alignment for a beam prefix."""
    if not labels:return 0.
    p=np.asarray(probabilities);states=[0]
    for label in labels:states.extend([int(label),0])
    logs=np.full(p.shape,-np.inf,dtype=np.float64);np.log(p,out=logs,where=p>0)
    steps,len_states=p.shape[0],len(states)
    scores=np.full(len_states,-np.inf);scores[0]=logs[0,0]
    if len_states>1:scores[1]=logs[0,states[1]]
    back=np.zeros((steps,len_states),np.int32)
    for t in range(1,steps):
        following=np.full(len_states,-np.inf)
        for s,label in enumerate(states):
            predecessors=[s]
            if s:predecessors.append(s-1)
            if s>1 and label and label!=states[s-2]:predecessors.append(s-2)
            chosen=max(predecessors,key=lambda k:scores[k]);back[t,s]=chosen;following[s]=scores[chosen]+logs[t,label]
        scores=following
    end=max([len_states-1,len_states-2],key=lambda k:scores[k])
    if not math.isfinite(float(scores[end])):return 0.
    path=[end]
    for t in range(steps-1,0,-1):path.append(int(back[t,path[-1]]))
    path.reverse();seen=set();values=[]
    for t,state in enumerate(path):
        if state%2 and state not in seen:seen.add(state);values.append(float(p[t,states[state]]))
    return float(np.mean(values)) if len(values)==len(labels) else 0.


class DirectQuadCrop:
    def __init__(self):
        from third_party.PaddleOCR_suite.processors import CropByPolys
        self.inner=CropByPolys()
    def get_minarea_rect_crop(self,pixels,box):
        return self.inner.get_rotate_crop_image(pixels,np.asarray(box,dtype=np.float32))


def configure_pipeline(pipeline,recipe):
    from scripts.paddle_refined_runtime import CountNativeCrops
    geometry=recipe.get('crop_geometry','minarea')
    if geometry=='native_quad':pipeline.cropper=CountNativeCrops(DirectQuadCrop(),pipeline)
    elif geometry!='minarea':raise ValueError('Unknown crop geometry')
    decoder=recipe.get('decoder','greedy')
    if decoder=='greedy':return pipeline
    if decoder!='prefix_beam5':raise ValueError('Unknown decoder')
    def decode(pixels):
        data=pipeline.pre.rec_input(pixels);output=pipeline.rec.run(None,{pipeline.rec.get_inputs()[0].name:data})[0]
        greedy,confidence=pipeline.pre.decoder([output]);labels=ctc_prefix_beam(output[0],recipe.get('beam_width',5),recipe.get('beam_top_symbols',8))
        text=normalize(''.join(pipeline.pre.decoder.character[i] for i in labels))
        score=float(confidence[0]) if text==normalize(greedy[0]) else ctc_alignment_confidence(output[0],labels)
        result=(text,score);pipeline.records.append(result);return result
    pipeline.decode=decode
    return pipeline


def source_hashes():return {**native_source_hashes(),'pp6_research_runtime_sha256':digest(__file__)}


def pipeline_from_directory(base,threads=4):
    from scripts.paddle_native_rows_runtime import pipeline_from_directory as native
    runtime=json.loads((Path(base)/'onnx/runtime.json').read_text(encoding='utf-8'));record=runtime['pp6_research']
    if record['source_hashes']!=source_hashes() or record['policy_sha256']!=digest(POLICY):raise ValueError('PP6 research source/policy changed')
    return configure_pipeline(native(base,threads),record['recipe'])


def install():
    from ocr.adaptation import runtime
    from scripts.paddle_native_rows_runtime import install as install_native
    if getattr(runtime.pipeline_from_directory,'_pp6_research_dispatch',False):return
    install_native();original=runtime.pipeline_from_directory
    def dispatch(base,threads=4):
        value=json.loads((Path(base)/'onnx/runtime.json').read_text(encoding='utf-8'))
        if value['family']=='paddle_pp6_research':return pipeline_from_directory(base,threads)
        return original(base,threads)
    dispatch._pp6_research_dispatch=True;runtime.pipeline_from_directory=dispatch
