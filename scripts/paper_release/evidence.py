"""Reproducible error strata, deployment identities and a blind review packet."""
from collections import defaultdict
import csv
from pathlib import Path
import random

from .common import ROOT,config,read,save,sha,state


def run(folder):
    import cv2,numpy as np
    from ocr.data import read_split,image
    from ocr.metrics import text_scores
    cfg=config();models=read(folder/'selected_registry.json');rows=read_split(ROOT/cfg['dataset'],'val','det')
    strata=[]
    for row in rows:
        pix=image(row['path']);h,w=pix.shape[:2];ratio=w/h
        strata.append({'label_length':str(len(row['text'])),'plate_aspect': 'wide_2plus' if ratio>=2 else 'compact_under2'})
    diagnostics={};identities={}
    for model,spec in models.items():
        ledger=read(spec['release_validation_ledger']);records=[ledger['rows'][str(i)] for i in range(len(rows))]
        grouped=defaultdict(list)
        for record,features in zip(records,strata):
            for key,value in features.items():grouped[(key,value)].append(record)
        scores={}
        for (feature,value),part in grouped.items():
            scores.setdefault(feature,{})[value]=text_scores([r['prediction'] for r in part],[r['reference'] for r in part])
        diagnostics[model]={'split':'val','strata':scores,'errors':[r for r in records if r['prediction']!=r['reference']],
            'interpretation':'Descriptive validation diagnostics. Aspect ratio is a proxy, not ground-truth row count; errors do not prove an architecture ceiling.'}
        runtime_path=Path(spec['directory'])/'onnx/runtime.json'
        identities[model]={'directory':spec['directory'],'adapter':spec.get('adapter','registered_runtime'),'recipe':spec.get('release_recipe',{}),
            'artifact_sha256':spec['release_artifacts'],'runtime':read(runtime_path) if runtime_path.exists() else None,
            'validation_scores':spec['validation_scores'],'additional_training_trials_this_release':0,
            'recognizer_artifacts':spec.get('recognizer_artifacts'),
            'official_variant_status':'Unfinetuned official REC candidate' if spec.get('release_recipe',{}).get('recognizer') else 'Existing validation-selected trained artifacts'}
    save(folder/'validation_diagnostics.json',diagnostics);save(folder/'deployment_identities.json',identities)

    # Reviewers see images and opaque IDs only. The key is deliberately separate.
    # This prepares an audit; it does not fabricate a completed human review.
    test=read_split(ROOT/cfg['dataset'],'test','det');indices=sorted(random.Random(cfg['seed']).sample(range(len(test)),min(128,len(test))))
    packet=folder/'label_review';packet.mkdir(exist_ok=True);key=[];forms=[];tiles=[]
    for number,index in enumerate(indices,1):
        row=test[index];pixels=image(row['path']);ident=f'R{number:04d}';path=packet/'images'/f'{ident}.png';path.parent.mkdir(exist_ok=True)
        if not cv2.imwrite(str(path),pixels):raise IOError('Review image write failed')
        key.append({'review_id':ident,'image':row['relative'],'source_reference':row['text'],'image_sha256':sha(path)})
        forms.append({'review_id':ident,'transcription':'','legible_yes_no':'','reviewer':'','notes':''})
        h,w=pixels.shape[:2];scale=min(220/w,86/h);resized=cv2.resize(pixels,(max(1,round(w*scale)),max(1,round(h*scale))))
        tile=np.full((114,232,3),255,np.uint8);tile[24:24+resized.shape[0],6:6+resized.shape[1]]=resized
        cv2.putText(tile,ident,(6,17),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA);tiles.append(tile)
        if len(tiles)==32 or number==len(indices):
            while len(tiles)<32:tiles.append(np.full_like(tile,255))
            page=np.concatenate([np.concatenate(tiles[i:i+4],axis=1) for i in range(0,32,4)],axis=0)
            cv2.imwrite(str(packet/f'blind_sheet_{(number-1)//32+1:02d}.png'),page);tiles=[]
    with (packet/'blind_transcription.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(forms[0]));writer.writeheader();writer.writerows(forms)
    save(packet/'reference_key_keep_from_reviewers.json',key)
    save(packet/'status.json',{'status':'prepared_not_human_reviewed','split':'repeated_current_test','sampling':'128 deterministic random images, independent of predictions',
        'reviewers_completed':0,'instruction':'Two reviewers independently transcribe only blind images/form; adjudicate disagreements before comparing with the separate reference key. Do not tune models on corrections.',
        'number_of_images':len(indices),'test_used_for_selection':False})
    state(folder,'evidence',1,1)
    return {'diagnostics':str(folder/'validation_diagnostics.json'),'deployment_identities':str(folder/'deployment_identities.json'),'label_review':str(packet/'status.json')}
