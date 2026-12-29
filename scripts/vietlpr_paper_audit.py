"""Validation diagnostics for the pinned VietLPR; never evaluate the test split."""
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['VN_LPR_OCR_CONFIG'] = str(ROOT/'configs/ocr/vnlp_training.json')
OUT = ROOT/'runs/ocr_vnlp/research/paper_vietlpr'


def main():
    import cv2
    import numpy as np
    from ocr.config import save_json
    from ocr.cpu_protocol import apply
    from ocr.data import read_split, image
    from ocr.metrics import normalize, text_scores
    from scripts.vnlp_user_selection import reuse_user_pin, load_pin
    from third_party.VietLPR_v2.inference import LPR, sort_lines
    protocol = apply(); cv2.setNumThreads(1)
    reuse_user_pin()
    folder = ROOT/'runs/ocr_vnlp/VietLPR_v1/onnx'
    infer = LPR(str(folder/'det.onnx'), str(folder/'rec.onnx'), str(folder/'lpr_config.json'), threads=4)
    dataset = ROOT/'data/prepared/vn-plate-dataset_vnlp'
    # Test access is restricted to group/pixel identifiers for split integrity.
    indexes = {key: defaultdict(set) for key in ('group_id','image_pixel_sha256','crop_pixel_sha256')}
    metadata = []
    for line in (dataset/'samples.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        for key, index in indexes.items():
            if row.get(key): index[row[key]].add(row['split'])
        if row['split'] == 'val': metadata.append(row)
    overlaps = {key: [k for k,v in index.items() if len(v)>1] for key,index in indexes.items()}
    save_json(OUT/'split_integrity.json', {'overlap_counts':{k:len(v) for k,v in overlaps.items()},
        'examples':{k:v[:10] for k,v in overlaps.items()}, 'test_access':'identifiers only; no test predictions'})
    if any(overlaps.values()): raise ValueError('Cross-split group/pixel overlap: inspect before research')
    train_rec = read_split(dataset,'train','rec')
    timesteps = int(infer.rec.get_outputs()[0].shape[1])
    impossible = [r['relative'] for r in train_rec if len(r['text'])+sum(a==b for a,b in zip(r['text'],r['text'][1:]))>timesteps]
    save_json(OUT/'ctc_feasibility.json', {'timesteps':timesteps,'train_lines':len(train_rec),'impossible_labels':impossible})
    if impossible: raise ValueError('CTC targets cannot be represented')
    rows = read_split(dataset,'val','det')
    refs = [r['text'] for r in rows]
    pixels = [image(r['path']) for r in rows]
    predictions=[]; oracle=[]; detail=[]; probs=[]
    from PIL import Image, ImageDraw
    errors=[]
    for i,(row,im) in enumerate(zip(rows,pixels)):
        result=infer(im); prediction=normalize(result['plate']); predictions.append(prediction)
        order=sort_lines(row['boxes'])
        crops=[infer.crop(im,row['boxes'][j]) for j in order]
        oracle_text=normalize(''.join(t for t,c in infer.recognize(crops))) if crops else ''
        oracle.append(oracle_text)
        if prediction!=row['text']:
            detail.append({'index':i,'relative':row['relative'],'reference':row['text'],'prediction':prediction,
                'gt_box_oracle':oracle_text,'gt_lines':len(row['boxes']),'predicted_lines':len(result['boxes']),
                'oracle_recovers':oracle_text==row['text']})
            panel=Image.new('RGB',(420,220),'white'); draw=ImageDraw.Draw(panel)
            display=im.copy()
            for q in row['boxes']: cv2.polylines(display,[np.int32(q)],True,(0,200,0),1)
            for q in result['boxes']: cv2.polylines(display,[np.int32(q)],True,(0,0,255),1)
            picture=Image.fromarray(cv2.cvtColor(display,cv2.COLOR_BGR2RGB)); picture.thumbnail((410,145)); panel.paste(picture,(5,5))
            draw.text((5,154),f"#{i} GT {row['text']} | predicted {prediction}",fill='black')
            draw.text((5,176),f'GT boxes oracle {oracle_text} | green GT / red DET',fill='black')
            errors.append(panel)
        if i%400==0: print('AUDIT_VAL',i,len(rows),flush=True)
    scores=text_scores(predictions,refs)
    if scores!=load_pin('VietLPR_v1')['scores']: raise ValueError(f'Pinned inference mismatch: {scores}')
    by_path={m['det_image']:m['group_id'] for m in metadata}
    records=[{'relative':r['relative'],'group_id':by_path[r['relative']], 'reference':r['text'],
              'prediction':p,'oracle':o} for r,p,o in zip(rows,predictions,oracle)]
    save_json(OUT/'baseline_predictions.json',records)
    save_json(OUT/'baseline_audit.json',{'selection_split':'val','test_used':False,'cpu_protocol':protocol,
        'scores':scores,'gt_box_oracle_scores':text_scores(oracle,refs),'oracle_is_deployable':False,
        'errors':detail,'oracle_recovers_errors':sum(r['oracle_recovers'] for r in detail),
        'line_count_mismatch_errors':sum(r['gt_lines']!=r['predicted_lines'] for r in detail),
        'onnx_bytes':{t:(folder/f'{t}.onnx').stat().st_size for t in ('det','rec')}})
    if errors:
        montage=Image.new('RGB',(420*3,220*((len(errors)+2)//3)),(32,32,32))
        for j,panel in enumerate(errors):montage.paste(panel,((j%3)*420,(j//3)*220))
        montage.save(OUT/'validation_errors.png')
    print('AUDIT_COMPLETE',json.dumps({'baseline':scores,'oracle':text_scores(oracle,refs),'oracle_recovers':sum(r['oracle_recovers'] for r in detail)}),flush=True)


if __name__=='__main__': main()
