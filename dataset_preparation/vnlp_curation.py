"""Chốt tập sạch: bằng chứng từng ảnh, không đổi GT theo OCR đoán."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import re
import zipfile

import cv2
import numpy as np
from PIL import Image

from . import vnlp as prep, vnlp_bounds as bounds
from .geometry import encoded_jpeg, intersection_area, rectify_crop, validate_quad
from .io import sha256_file
from .line_envelopes import propose_line

POLICY = prep.ROOT/"configs/dataset/vnlp_curation.json"


def policy():
    value=prep.read_json(POLICY)
    if value['automatic_label_replacement'] or value['selection_uses_split']:
        raise ValueError('Không sửa nhãn tự động hoặc chọn ảnh theo split')
    return value


def normalized_reading(text):
    """Chỉ bỏ dấu phân cách; không xoá chữ lạ để ép khớp GT."""
    value=re.sub(r'[\s.\-·•]+','',text.upper())
    return value if re.fullmatch('[A-Z0-9]+',value) else None


def ensure_assets(settings=None):
    """Tải đúng artifact nhỏ vào dự án; không cài framework GPU."""
    import urllib.request
    settings=settings or policy();path=prep.ROOT/settings['recognizer_path']
    if not path.is_file():
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.download')
        request=urllib.request.Request(settings['recognizer_url'],headers={'User-Agent':'vn-lpr-data-curation/1'})
        with urllib.request.urlopen(request,timeout=90) as response,temporary.open('wb') as stream:
            for chunk in iter(lambda:response.read(1024*1024),b''):stream.write(chunk)
        if sha256_file(temporary)!=settings['recognizer_sha256']:raise ValueError('SHA model đối chiếu không đúng')
        temporary.replace(path)
    if path.stat().st_size!=settings['recognizer_bytes'] or sha256_file(path)!=settings['recognizer_sha256']:
        raise ValueError('Model đối chiếu nhãn khác artifact đã chốt')
    return path


@lru_cache(maxsize=1)
def recognizer():
    import onnxruntime as ort
    path=ensure_assets()
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    chars=['blank']+session.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
    return session,chars


def recognize(images):
    session,chars=recognizer()
    height=48
    width=max(math.ceil(height*im.shape[1]/im.shape[0]) for im in images)
    width=max(16,min(960,width))
    tensor=np.zeros((len(images),3,height,width),np.float32)
    for i,image in enumerate(images):
        resized_width=min(width,max(1,math.ceil(height*image.shape[1]/image.shape[0])))
        pixels=cv2.resize(image,(resized_width,height)).astype(np.float32).transpose(2,0,1)/127.5-1
        tensor[i,:,:,:resized_width]=pixels
    probabilities=session.run(None,{session.get_inputs()[0].name:tensor})[0]
    results=[]
    for probabilities_one in probabilities:
        indices=probabilities_one.argmax(axis=1);scores=probabilities_one.max(axis=1)
        text=[];confidence=[];last=-1
        for index,score in zip(indices,scores):
            if index and index!=last:
                char=chars[int(index)];text.append(char)
                if char.isalnum():confidence.append(float(score))
            last=index
        raw=''.join(text)
        results.append({'raw':raw,'text':normalized_reading(raw),
                        'mean':float(np.mean(confidence)) if confidence else 0.,
                        'minimum':min(confidence,default=0.)})
    return results


def model_identity():
    settings=policy();path=ensure_assets(settings)
    import onnxruntime
    return {'detector':prep.annotation_model_identity(),
            'recognizer':{'name':path.name,'sha256':sha256_file(path),'source_url':settings['recognizer_url']},
            'onnxruntime':onnxruntime.__version__,'opencv':cv2.__version__}


def repair_geometry(rgb,texts):
    """Dùng lại fit nét cũ sau khi DB đã tìm đúng dòng, không dùng nửa ảnh."""
    analysis,inverse,_,_=bounds.analysis_plate(rgb)
    h,w=analysis.shape[:2];pad=24
    image=cv2.copyMakeBorder(cv2.cvtColor(analysis,cv2.COLOR_RGB2BGR),pad,pad,pad,pad,
                            cv2.BORDER_CONSTANT,value=(190,190,190))
    boxes,_=bounds.detector()(image)
    candidates=[]
    if boxes is None:return None
    for box in boxes:
        q=bounds.ordered_quad(box-pad)
        width=np.linalg.norm(q[1]-q[0]);height=np.linalg.norm(q[3]-q[0]);cx,cy=q.mean(axis=0)
        if width>.25*w and .1*h<height<(.95 if len(texts)==1 else .68)*h and .1*w<cx<.9*w and .05*h<cy<.95*h:
            candidates.append(q)
    if len(candidates)!=len(texts):return None
    candidates.sort(key=lambda q:float(q[:,1].mean()))
    seeds=[cv2.perspectiveTransform(q[None],inverse)[0].tolist() for q in candidates]
    objects=[];diagnostics=[]
    for i,(seed,text) in enumerate(zip(seeds,texts)):
        result=propose_line(rgb,seed,[s for j,s in enumerate(seeds) if j!=i],text)
        if result['status']!='supported':return None
        if not .25<result['relative_area']<1.2:return None
        points=validate_quad(result['points'],rgb.shape[1],rgb.shape[0])
        objects.append({'transcription':text,'points':points})
        diagnostics.append(result)
    prep.validate_objects(objects,rgb.shape[1],rgb.shape[0])
    return {'objects':objects,'diagnostics':diagnostics,'method':'existing_native_edges_after_whole_plate_DB'}


def crop_quality(bgr,settings,character_count=None):
    h,w=bgr.shape[:2]
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    span=float(np.percentile(gray,95)-np.percentile(gray,5))
    normalized=cv2.resize(gray,(max(8,round(w*32/h)),32))
    focus=float(cv2.Laplacian(normalized,cv2.CV_64F).var())
    reasons=[]
    minimum_width=settings['minimum_line_width_px'] if character_count is None else min(
        settings['minimum_line_width_px'],character_count*settings['minimum_pixels_per_character'])
    if h<settings['minimum_glyph_height_px'] or w<minimum_width:reasons.append('insufficient_native_resolution')
    if span<settings['minimum_gray_span']:reasons.append('insufficient_pixel_contrast')
    if focus<settings['minimum_focus_at_height_32']:reasons.append('severe_blur')
    return {'height':h,'width':w,'gray_span':span,'focus_h32':focus,'problems':reasons}


def expanded_quad(points,factor,width,height):
    q=np.float32(points);centre=q.mean(axis=0)
    return np.clip((q-centre)*factor+centre,[0,0],[width-1,height-1]).tolist()


def isolate_line(rgb,objects,index):
    """Chỉ che dòng bên cạnh trong ảnh đối chiếu mở rộng; REC gốc giữ nguyên."""
    if len(objects)==1:return rgb
    upper,lower=[np.float32(o['points']) for o in objects]
    def edge(q,a,b,x):
        slope=(q[b,1]-q[a,1])/max(1e-6,q[b,0]-q[a,0])
        return q[a,1]+slope*(x-q[a,0])
    yy,xx=np.mgrid[:rgb.shape[0],:rgb.shape[1]]
    separator=(edge(upper,3,2,xx)+edge(lower,0,1,xx))/2
    owned=yy<=separator if index==0 else yy>=separator
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    background=np.median(rgb[gray>=np.percentile(gray,75)],axis=0).astype(np.uint8)
    result=rgb.copy();result[~owned]=background
    return result


_ARCHIVE=None
_SETTINGS=None


def _initialize(path,settings):
    global _ARCHIVE,_SETTINGS
    cv2.setNumThreads(1)
    _ARCHIVE=zipfile.ZipFile(path);_SETTINGS=settings


def _check_one(arguments):
    row,proposal,manual=arguments
    # Bộ chọn không được đọc split của ảnh.
    row={k:v for k,v in row.items() if k!='split'}
    result={'sample_id':row['sample_id'],'image_sha256':row['image_sha256'],
            'proposal_signature':proposal['proposal_signature'],'text':row['text'],
            'objects':[],'quality':[],'readings':[],'status':'unresolved'}
    try:
        rgb=prep.read_plate(row,_ARCHIVE);image=Image.fromarray(rgb)
        objects=manual.get('objects') if manual and manual['action']=='approve' else proposal['objects']
        result['geometry_method']='previous_visual_review' if manual and manual['action']=='approve' else proposal.get('method')
        if not objects:
            repaired=repair_geometry(rgb,prep.row_texts(row['text'],row['subset']))
            if not repaired:
                result['reason']='geometry_not_safely_established';return result
            objects=repaired['objects'];result['geometry_method']=repaired['method']
        prep.validate_objects(objects,image.width,image.height)
        if ''.join(o['transcription'] for o in objects)!=row['text']:
            result['reason']='source_and_row_text_conflict';return result
        images=[]
        for object_index,obj in enumerate(objects):
            tight=rectify_crop(image,obj['points'],preserve_text_order=True)
            pixels=cv2.imdecode(np.frombuffer(encoded_jpeg(tight),np.uint8),cv2.IMREAD_COLOR)
            quality=crop_quality(pixels,_SETTINGS,len(obj['transcription']));result['quality'].append(quality)
            isolated=Image.fromarray(isolate_line(rgb,objects,object_index))
            wide=rectify_crop(isolated,expanded_quad(obj['points'],_SETTINGS['expanded_view_factor'],image.width,image.height),preserve_text_order=True)
            wide_pixels=cv2.cvtColor(np.asarray(wide),cv2.COLOR_RGB2BGR)
            images.extend([pixels,wide_pixels])
        if any(q['problems'] for q in result['quality']):
            result['reason']='native_pixel_quality_not_sufficient';return result
        readings=recognize(images)
        result['readings']=readings;result['objects']=objects
        strict=True;moderate=True
        for i,obj in enumerate(objects):
            pair=readings[i*2:i*2+2]
            strict &= all(r['text']==obj['transcription'] and r['mean']>=_SETTINGS['strict_mean_confidence']
                          and r['minimum']>=_SETTINGS['strict_min_character_confidence'] for r in pair)
            moderate &= any(r['text']==obj['transcription'] and r['mean']>=_SETTINGS['family_mean_confidence']
                            and r['minimum']>=_SETTINGS['family_min_character_confidence'] for r in pair)
        result['status']='strict_corroboration' if strict else 'family_corroboration_candidate' if moderate else 'unresolved'
        result['reason']='source_label_matches_two_views' if strict else 'source_label_needs_additional_evidence'
    except (ValueError,cv2.error,np.linalg.LinAlgError) as error:
        result['reason']='annotation_check_failed';result['error']=str(error)
    return result


def check_all(cfg=None,limit=None):
    cfg=cfg or prep.config();settings=policy();planned=prep.plan(cfg)
    info=prep.read_json(prep.work(cfg)/'latest_proposals.json')
    proposals=prep.read_proposal_ledger(prep.ROOT/info['ledger'])
    manual={sid:d for sid,d in prep.read_decisions(cfg).items()
            if not d.get('review_kind','visual_review').startswith('automatic')}
    key=prep.signature([settings,model_identity(),sha256_file(Path(__file__)),
        sha256_file(Path(__file__).with_name('line_envelopes.py')),
        sha256_file(Path(__file__).with_name('vnlp_bounds.py')),info['signature'],
        {sid:{k:d[k] for k in ('action','image_sha256','objects')} for sid,d in manual.items()}])
    folder=prep.work(cfg)/'curation'/key[:24];folder.mkdir(parents=True,exist_ok=True)
    journal=folder/'checks.jsonl';complete=prep.read_proposal_ledger(journal)
    rows=planned['images'] if limit is None else planned['images'][:limit]
    missing=[(r,proposals[r['sample_id']],manual.get(r['sample_id'])) for r in rows if r['sample_id'] not in complete]
    with journal.open('a',encoding='utf-8') as stream,ProcessPoolExecutor(max_workers=settings['workers'],
            initializer=_initialize,initargs=(str(prep.ROOT/cfg['source_zip']),settings)) as pool:
        for result in pool.map(_check_one,missing,chunksize=8):
            stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush()
            complete[result['sample_id']]=result
            if len(complete)%1000==0:print(f"Kiểm chữ/crop: {len(complete)}/{len(rows)}",flush=True)
    receipt={'signature':key,'journal':str(journal.relative_to(prep.ROOT)),
             'source_sha256':cfg['source_sha256'],'proposal_signature':info['signature'],
             'policy':settings,'models':model_identity(),'images':len(rows),
             'states':dict(Counter(complete[r['sample_id']]['status'] for r in rows))}
    prep.save_json(prep.work(cfg)/'latest_curation.json',receipt)
    return receipt


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--limit',type=int)
    args=parser.parse_args();print(check_all(limit=args.limit),flush=True)
