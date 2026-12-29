"""Read-only dataset audit; v2 is regression evidence, never a fresh test."""
from collections import Counter,defaultdict
import csv
import io
import json
from pathlib import Path
import zipfile
import hashlib

from .common import ROOT,config,read,save,sha,state


def pixel_hash(pixels):
    return hashlib.sha256(str(pixels.shape).encode()+pixels.tobytes()).hexdigest()


def run(folder):
    import cv2,numpy as np
    from ocr.data import read_split,image
    cfg=config();dataset=ROOT/cfg['dataset'];manifest=read(dataset/'manifest.json')
    records=[json.loads(s) for s in (dataset/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    keys=['group_id','text','image_sha256','image_pixel_sha256','crop_pixel_sha256'];seen={key:defaultdict(set) for key in keys}
    for record in records:
        for key in keys:seen[key][record[key]].add(record['split'])
    overlap={key:[v for v,splits in index.items() if len(splits)>1] for key,index in seen.items()}
    if any(overlap.values()):raise ValueError('Cross-split overlap in prepared VNLP')
    methods={split:dict(Counter(r['review']['review_kind'] for r in records if r['split']==split)) for split in ['train','val','test']}
    report={'dataset_fingerprint':manifest['content_fingerprint'],'split_summary':manifest['split_summary'],
        'cross_split_overlap_counts':{key:len(values) for key,values in overlap.items()},'review_methods_by_split':methods,
        'curation_policy':read(ROOT/'configs/dataset/vnlp_curation.json'),'pretraining_overlap_status':'Not established; pretrained source datasets are not fully available.',
        'scope':'Quality/OCR-corroborated VNLP-derived subset; not representative of all road scenes.',
        'visual_review_status':'Recorded source review decisions, not an independent two-human audit.'}
    save(folder/'data_audit.json',report)

    archive=ROOT/cfg['supplementary_dataset_zip'];dest=folder/'supplementary/v2';dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target=dest/name
            if not target.resolve().is_relative_to(dest.resolve()):raise ValueError('Unsafe supplementary archive path')
            if not name.endswith('/') and not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
    source=dest/'vn-plate-dataset_v2';old=[]
    # Original v2 split labels are preserved. All are development-exposed.
    for split in ['train','val','test']:
        for row in read_split(source,split,'det'):old.append({**row,'original_split':split})
    reference_pixels={};reference_gray=[];labels={r['text'] for r in records}
    for split in ['train','val','test']:
        rr=read_split(dataset,split,'det')
        for index,row in enumerate(rr):
            pixels=image(row['path']);reference_pixels[pixel_hash(pixels)]=row['relative']
            gray=cv2.resize(cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY),(32,32))
            dct=cv2.dct(gray.astype(np.float32))[:8,:8];bits=(dct>np.median(dct)).reshape(-1)
            packed=sum(int(v)<<j for j,v in enumerate(bits));reference_gray.append((packed,row['relative'],row['text']))
            if index%500==0:state(folder,'dataset_overlap_index',index,len(rr),split=split)
    accepted=[];excluded=[]
    for index,row in enumerate(old):
        pixels=image(row['path']);exact=reference_pixels.get(pixel_hash(pixels));reason=None;nearest=None
        if exact:reason='exact_decoded_pixels'
        elif row['text'] in labels:reason='same_plate_string_conservative_exclusion'
        else:
            gray=cv2.resize(cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY),(32,32));dct=cv2.dct(gray.astype(np.float32))[:8,:8]
            packed=sum(int(v)<<j for j,v in enumerate((dct>np.median(dct)).reshape(-1)))
            distance,path,text=min(((packed^h).bit_count(),p,t) for h,p,t in reference_gray)
            if distance<=6:reason='near_duplicate_candidate';nearest={'distance':distance,'relative':path,'text':text}
        record={'path':str(row['path']),'relative':row['relative'],'reference':row['text'],'original_split':row['original_split'],
            'group_id':row['text'],'reason':reason,'nearest':nearest,'sha256':sha(row['path'])}
        (excluded if reason else accepted).append(record)
        if index%100==0:state(folder,'v2_overlap_screening',index,len(old))
    save(folder/'supplementary/accepted.json',accepted);save(folder/'supplementary/excluded.json',excluded)
    summary={'source_zip':str(archive),'source_zip_sha256':sha(archive),'original_rows':len(old),'accepted_rows':len(accepted),
        'accepted_groups':len(set(r['group_id'] for r in accepted)),'excluded_by_reason':dict(Counter(r['reason'] for r in excluded)),
        'prior_development_use':True,'fresh_holdout':False,'independence':'Screened against current VNLP by plate identity, exact decoded pixels and conservative perceptual hash; pretraining overlap and all source lineage remain unknown.',
        'allowed_claim':'Supplementary cross-dataset regression on the earlier v2 corpus, not blind or fully independent test.'}
    save(folder/'supplementary/summary.json',summary)
    return {'dataset':report,'supplementary':summary}
