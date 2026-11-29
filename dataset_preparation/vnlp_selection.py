"""Chọn bản bàn giao từ bằng chứng; không sửa chữ theo dự đoán OCR."""

from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import inspect
import json
import zipfile

import cv2
import numpy as np
from PIL import Image

from . import vnlp as prep, vnlp_curation as curation
from .geometry import encoded_jpeg,rectify_crop


def restore_review_inputs(cfg=None):
    """Khôi phục hồ sơ duyệt đã lưu khi dựng lại từ ZIP trên máy mới."""
    cfg=cfg or prep.config();folder=prep.work(cfg)
    path=(prep.ROOT/cfg['source_reviews']).with_name('review_inputs.json')
    if (folder/'decisions.json').exists() or (folder/'latest_curation.json').exists() or not path.is_file():return
    saved=prep.read_json(path)
    if saved['source_sha256']!=cfg['source_sha256']:raise ValueError('Hồ sơ duyệt thuộc ZIP khác')
    info=prep.read_json(folder/'latest_proposals.json')
    proposals=prep.read_proposal_ledger(prep.ROOT/info['ledger'])
    decisions={}
    for sid,review in saved['assessment_inputs'].items():
        if sid not in proposals or review['image_sha256']!=proposals[sid]['image_sha256']:
            raise ValueError('Ảnh duyệt pilot khác nguồn proposal')
        decisions[sid]={**review,'proposal_signature':proposals[sid]['proposal_signature'],
            'review_kind':'visual_review','reviewer':'replayed recorded visual pilot',
            'reason':'Khôi phục crop pilot đã xem từ hồ sơ cố định'}
    prep.save_json(folder/'decisions.json',decisions)
    # Không dùng các duyệt sau kiểm làm đầu vào cho lượt kiểm đầu tiên.
    prep.save_json(folder/'visual_reviews.json',saved['visual_reviews'])


def ensure_curation(cfg=None):
    """Dùng lại kiểm đầy đủ nếu pixel/nhãn/crop không đổi sau duyệt trực quan."""
    cfg=cfg or prep.config();restore_review_inputs(cfg);path=prep.work(cfg)/'latest_curation.json'
    if not path.exists():return curation.check_all(cfg)
    receipt=prep.read_json(path)
    planned=prep.plan(cfg);current=prep.read_json(prep.work(cfg)/'latest_proposals.json')
    code=prep.signature([prep.sha256_file(Path(curation.__file__)),
        prep.sha256_file(Path(__file__).with_name('line_envelopes.py')),
        prep.sha256_file(Path(__file__).with_name('vnlp_bounds.py')),curation.model_identity()])
    if (receipt['images']!=len(planned['images']) or receipt['source_sha256']!=cfg['source_sha256']
            or receipt['policy']!=curation.policy() or receipt['proposal_signature']!=current['signature']
            or receipt.get('assessment_code_signature',code)!=code):
        return curation.check_all(cfg)
    records=prep.read_proposal_ledger(prep.ROOT/receipt['journal'])
    if set(records)!={r['sample_id'] for r in planned['images']}:raise ValueError('Bằng chứng thiếu ảnh nguồn')
    manual={sid:d for sid,d in prep.read_decisions(cfg).items() if not d.get('review_kind','visual_review').startswith('automatic')}
    if 'assessment_code_signature' not in receipt:
        inputs={sid:{k:d[k] for k in ('action','image_sha256','objects')} for sid,d in manual.items()}
        expected=prep.signature([receipt['policy'],receipt['models'],prep.sha256_file(Path(curation.__file__)),
            prep.sha256_file(Path(__file__).with_name('line_envelopes.py')),
            prep.sha256_file(Path(__file__).with_name('vnlp_bounds.py')),receipt['proposal_signature'],inputs])
        if expected!=receipt['signature']:raise ValueError('Không tái dựng được đầu vào lượt kiểm đã lưu')
        receipt['assessment_manual_inputs']=inputs
        receipt['assessment_code_signature']=code
        prep.save_json(path,receipt)
    for row in planned['images']:
        record=records[row['sample_id']]
        if row['text']!=record['text'] or row['image_sha256']!=record['image_sha256']:
            raise ValueError('Nhãn/pixel đã đổi; cần kiểm lại ảnh tương ứng')
        decision=manual.get(row['sample_id'],{})
        if decision.get('action')=='approve' and decision['objects']!=record['objects']:
            raise ValueError('Crop duyệt thủ công khác crop đã kiểm; cần đánh giá lại')
    return receipt


def record_visual_reviews(actions,cfg=None):
    """Ghi các ảnh thực sự đã xem; không phê duyệt hàng loạt ngoài danh sách."""
    cfg=cfg or prep.config();receipt=ensure_curation(cfg)
    records=prep.read_proposal_ledger(prep.ROOT/receipt['journal'])
    guard=prep.read_json(prep.work(cfg)/'repair_guard.json')
    path=prep.work(cfg)/'visual_reviews.json';saved=prep.read_json(path) if path.exists() else {}
    for action in actions:
        sid=action['sample_id'];record=records[sid]
        if action['action'] not in ('approve','exclude') or not action['reason'].strip():raise ValueError('Thiếu quyết định/lý do')
        if action['action']=='approve' and (not record['objects'] or not record['quality'] or
                any(q['problems'] for q in record['quality']) or not guard['samples'].get(sid,False)):
            raise ValueError('Ảnh không qua kiểm pixel/đủ nét; không thể duyệt')
        saved[sid]={'action':action['action'],'reason':action['reason'],'reviewer':'Codex visual inspection',
                    'review_kind':'visual_review','image_sha256':record['image_sha256'],
                    'proposal_signature':record['proposal_signature'],
                    'objects':record['objects'] if action['action']=='approve' else [],
                    'reviewed_utc':datetime.now(timezone.utc).isoformat()}
    prep.save_json(path,saved)
    return {'visual_reviews_recorded':len(saved)}


def distinct_photo_anchors(candidates,by_id):
    """Không đếm JPEG khác tên/cùng ảnh thành hai bằng chứng độc lập."""
    chosen=[]
    for sid in sorted(candidates):
        row=by_id[sid]
        if any(row['image_pixel_sha256']==by_id[other]['image_pixel_sha256'] or
               ((int(row['full_phash'])^int(by_id[other]['full_phash'])).bit_count()<4 and
                (int(row['full_dhash'])^int(by_id[other]['full_dhash'])).bit_count()<4)
               for other in chosen):continue
        chosen.append(sid)
    return chosen


def label_evidence_flags(check,settings):
    """Tính lại từ kết quả từng chữ, không tin riêng nhãn trạng thái."""
    objects=check.get('objects',[]);readings=check.get('readings',[])
    quality=check.get('quality',[])
    if (not objects or len(readings)!=2*len(objects) or len(quality)!=len(objects)
            or any(q['problems'] for q in quality)):
        return False,False,False
    strict=moderate=anchor=True
    for i,obj in enumerate(objects):
        pair=readings[i*2:i*2+2]
        def matches(r,mean,minimum):
            return (curation.normalized_reading(r['raw'])==obj['transcription']==r['text']
                    and r['mean']>=mean and r['minimum']>=minimum)
        strong=[matches(r,settings['strict_mean_confidence'],settings['strict_min_character_confidence']) for r in pair]
        strict &= all(strong)
        anchor &= any(strong)
        moderate &= any(matches(r,settings['family_mean_confidence'],settings['family_min_character_confidence']) for r in pair)
    return strict,moderate,anchor


def decide(row,check,anchors,settings,manual=None):
    """Không đọc split và không thay nhãn; thiếu bằng chứng thì loại có lý do."""
    common={'image_sha256':row['image_sha256'],'proposal_signature':check['proposal_signature'],
            'objects':[],'reviewer':'fixed_source_corroboration_policy',
            'review_kind':'automatic_exclusion','reviewed_utc':datetime.now(timezone.utc).isoformat()}
    if manual and not manual.get('review_kind','visual_review').startswith('automatic'):
        if manual['action']=='exclude':return dict(manual)
        if manual['image_sha256']!=row['image_sha256']:raise ValueError('Duyệt trực quan khác ảnh nguồn')
        # Quyết định trực quan chỉ giữ khi ảnh vẫn qua kiểm chất lượng pixel.
        if check['quality'] and not any(q['problems'] for q in check['quality']):
            return {**manual,'proposal_signature':check['proposal_signature'],'review_kind':'visual_review'}
    strict_proof,moderate_proof,_=label_evidence_flags(check,settings)
    strict=check['status']=='strict_corroboration' and strict_proof
    family=(check['status']=='family_corroboration_candidate' and moderate_proof and
            len(anchors.get(row['text'],[]))>=settings['family_minimum_distinct_photos'])
    if strict or family:
        if ''.join(o['transcription'] for o in check['objects'])!=row['text']:
            raise ValueError('Không được đổi GT theo OCR')
        return {**common,'action':'approve','objects':check['objects'],
                'review_kind':'automatic_source_corroboration',
                'reason':'Nhãn nguồn khớp hai vùng đối chiếu và đủ kiểm hình học/pixel' if strict else
                         'Nhãn nguồn được đối chiếu qua nhiều ảnh khác nhau cùng biển; crop đủ điều kiện',
                'evidence_kind':'two_crop_views' if strict else 'distinct_source_photos',
                'supporting_samples':anchors.get(row['text'],[])[:4] if family else [row['sample_id']]}
    reason=check.get('reason','source_label_not_sufficiently_corroborated')
    return {**common,'action':'exclude','reason':reason}


def finalize_decisions(cfg=None):
    cfg=cfg or prep.config();planned=prep.plan(cfg);receipt=prep.read_json(prep.work(cfg)/'latest_curation.json')
    if receipt['source_sha256']!=cfg['source_sha256'] or receipt['policy']!=curation.policy():
        raise ValueError('Bằng chứng không khớp nguồn/tiêu chí hiện tại')
    checks=prep.read_proposal_ledger(prep.ROOT/receipt['journal'])
    guard=prep.read_json(prep.work(cfg)/'repair_guard.json')
    if guard['curation_signature']!=receipt['signature']:
        raise ValueError('Chưa kiểm nét chữ của nhánh sửa box')
    by_id={r['sample_id']:r for r in planned['images']}
    if set(checks)!=set(by_id) or receipt['images']!=len(by_id):
        raise ValueError('Chưa kiểm đủ từng ảnh; không chốt')
    previous=prep.read_decisions(cfg)
    visual_path=prep.work(cfg)/'visual_reviews.json'
    if visual_path.exists():previous.update(prep.read_json(visual_path))
    conflict_path=prep.work(cfg)/'pixel_conflicts.json'
    conflict=prep.read_json(conflict_path) if conflict_path.exists() else {}
    conflict_samples=conflict.get('samples',{}) if conflict.get('curation_signature')==receipt['signature'] else {}
    candidates=defaultdict(list)
    for sid,record in checks.items():
        row=by_id[sid]
        if record['image_sha256']!=row['image_sha256'] or record['text']!=row['text']:
            raise ValueError('Bằng chứng ảnh/nhãn đã thay đổi')
        old=previous.get(sid,{})
        manually_excluded=(old.get('action')=='exclude' and not old.get('review_kind','visual_review').startswith('automatic'))
        if (record['status'] in ('strict_corroboration','family_corroboration_candidate') and
                guard['samples'].get(sid,True) and not manually_excluded and sid not in conflict_samples and
                label_evidence_flags(record,receipt['policy'])[2]):
            candidates[row['text']].append(sid)
    anchors={text:distinct_photo_anchors(ids,by_id) for text,ids in candidates.items()}
    decisions={}
    for row in planned['images']:
        sid=row['sample_id']
        check=checks[sid]
        if not guard['samples'].get(sid,True):
            check={**check,'status':'unresolved','reason':guard.get('reasons',{}).get(sid,'repaired_geometry_cannot_prove_full_ink_coverage')}
        decision=decide(row,check,anchors,receipt['policy'],previous.get(sid))
        if not guard['samples'].get(sid,True):
            decision={'action':'exclude','objects':[],'reason':check['reason'],
                      'review_kind':'automatic_exclusion','reviewer':'final_geometry_content_guard',
                      'image_sha256':row['image_sha256'],'proposal_signature':checks[sid]['proposal_signature'],
                      'reviewed_utc':datetime.now(timezone.utc).isoformat()}
        if sid in conflict_samples:
            if conflict_samples[sid]!=row['image_sha256']:raise ValueError('Xung đột pixel thuộc ảnh khác')
            decision={'action':'exclude','objects':[],'reason':'identical_input_has_conflicting_labels',
                      'review_kind':'automatic_exclusion','reviewer':'exact_exported_pixel_check',
                      'image_sha256':row['image_sha256'],'proposal_signature':checks[sid]['proposal_signature'],
                      'reviewed_utc':datetime.now(timezone.utc).isoformat()}
        if decision['action']=='approve':
            x1,y1,x2,y2=row['bbox'];prep.validate_objects(decision['objects'],x2-x1,y2-y1)
        decision['curation_signature']=receipt['signature']
        decision['evidence_sha256']=prep.signature(checks[sid])
        old=previous.get(sid,{})
        if {k:v for k,v in old.items() if k!='reviewed_utc'}=={k:v for k,v in decision.items() if k!='reviewed_utc'}:
            decision=old
        decisions[sid]=decision
    prep.save_json(prep.work(cfg)/'decisions.json',decisions)
    anchor_snapshot={text:[{k:by_id[sid][k] for k in ('sample_id','image_sha256','image_pixel_sha256','full_phash','full_dhash')}
                            for sid in ids] for text,ids in anchors.items()}
    prep.save_json(prep.work(cfg)/'family_anchors.json',{'curation_signature':receipt['signature'],'anchors':anchor_snapshot})
    summary={'source_images':len(decisions),'retained':sum(d['action']=='approve' for d in decisions.values()),
             'excluded':sum(d['action']=='exclude' for d in decisions.values()),
             'review_methods':dict(Counter(d['review_kind'] for d in decisions.values())),
             'exclusion_reasons':dict(Counter(d['reason'] for d in decisions.values() if d['action']=='exclude')),
             'curation_signature':receipt['signature'],'policy':receipt['policy'],
             'selection_note':'Đã lọc theo khả năng xác minh nhãn/crop và chất lượng; không phải mẫu đại diện mọi ảnh giao thông. '
                 'Đối chiếu tự động dùng PP-OCRv3 Latin nên có thể thiên về kiểu ảnh công cụ xác minh được; thứ hạng chỉ áp dụng phạm vi tập đã lọc. '
                 'Có duyệt trực quan bổ sung, không phải tất cả ảnh đều được duyệt thủ công.'}
    prep.save_json(prep.work(cfg)/'selection_summary.json',summary)
    return summary


def foreign_boundary_stroke(bgr,text):
    """Chặn viền biển mảnh kéo dài ở ngoài từ, không nhận nhầm chữ 1/I/L."""
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);h,w=gray.shape
    kh=max(3,round(h*.35)//2*2+1)
    contrast=cv2.subtract(cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((kh,kh),np.uint8)),gray)
    threshold,_=cv2.threshold(contrast,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask=(contrast>max(8,threshold*.85)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    for number,(x,y,cw,ch,area) in enumerate(stats[1:],1):
        side='left' if x+cw<w*.2 else 'right' if x>w*.8 else None
        if not side or ch<h*.65 or not (y<=1 or y+ch>=h-1):continue
        if (text[0] if side=='left' else text[-1]) in '1IL':continue
        yy,xx=np.where(labels==number)
        if len(xx)<4:continue
        eigenvalues,eigenvectors=np.linalg.eigh(np.cov(np.column_stack([xx,yy]).T))
        if (eigenvalues[1]/max(.1,eigenvalues[0])<64 or abs(eigenvectors[1,1])<.8
                or np.sqrt(max(0,eigenvalues[0]))>max(1.2,h*.035)):continue
        other=[s for i,s in enumerate(stats[1:],1) if i!=number and s[3]>=h*.55]
        if side=='right':
            end=max((int(s[0]+s[2]) for s in other if s[0]+s[2]<=x),default=x)
            gap=x-end
        else:
            start=min((int(s[0]) for s in other if s[0]>=x+cw),default=x+cw)
            gap=start-(x+cw)
        if gap>=max(2,h*.2):return True
    return False


def _guard_worker(argument):
    """Bao cả hình chữ nhật chứa mỗi ký tự để kiểm bảo thủ, không cắt nét."""
    from .line_envelopes import propose_line
    row,record=argument
    rgb=prep.read_plate(row,_ZIP);h,w=rgb.shape[:2];objects=record['objects']
    for i,obj in enumerate(objects):
        crop=rectify_crop(Image.fromarray(rgb),obj['points'],preserve_text_order=True)
        bgr=cv2.imdecode(np.frombuffer(encoded_jpeg(crop),np.uint8),cv2.IMREAD_COLOR)
        if foreign_boundary_stroke(bgr,obj['transcription']):
            return row['sample_id'],False,'crop_contains_plate_frame_or_foreign_stroke'
        seed=np.float32(obj['points'])
        result=propose_line(rgb,obj['points'],[o['points'] for j,o in enumerate(objects) if j!=i],obj['transcription'])
        if result['status']!='supported':return row['sample_id'],False,'repaired_geometry_cannot_prove_full_ink_coverage'
        direction=(seed[1]-seed[0])+(seed[2]-seed[3])
        angle=np.degrees(np.arctan2(direction[1],direction[0]))
        matrix=cv2.getRotationMatrix2D((w/2,h/2),float(angle),1.)
        corners=cv2.transform(np.float32([[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]]),matrix)[0]
        matrix[:,2]-=corners.min(axis=0)
        inverse=cv2.invertAffineTransform(matrix)
        for x1,y1,x2,y2 in result['component_bounds']:
            corners=np.float32([[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]])
            native=cv2.transform(corners,inverse)[0]
            if any(cv2.pointPolygonTest(seed,(float(x),float(y)),True)<-.5 for x,y in native):
                return row['sample_id'],False,'repaired_geometry_cannot_prove_full_ink_coverage'
    return row['sample_id'],True,None


def guard_repaired(cfg=None):
    cfg=cfg or prep.config();receipt=prep.read_json(prep.work(cfg)/'latest_curation.json')
    records=prep.read_proposal_ledger(prep.ROOT/receipt['journal'])
    by_id={r['sample_id']:r for r in prep.plan(cfg)['images']}
    selected=[(by_id[sid],r) for sid,r in records.items() if r['objects'] and r['quality'] and
              not any(q['problems'] for q in r['quality'])]
    key=prep.signature([receipt['signature'],inspect.getsource(_guard_worker),inspect.getsource(foreign_boundary_stroke)])
    dest=prep.work(cfg)/'repair_guard.json'
    if dest.exists() and prep.read_json(dest).get('signature')==key:return prep.read_json(dest)['summary']
    with ProcessPoolExecutor(max_workers=curation.policy()['workers'],initializer=_pixel_worker_init,
            initargs=(str(prep.ROOT/cfg['source_zip']),)) as pool:
        results=list(pool.map(_guard_worker,selected,chunksize=16))
    result={sid:passed for sid,passed,reason in results}
    reasons={sid:reason for sid,passed,reason in results if not passed}
    summary={'geometry_candidates_checked':len(result),'passed':sum(result.values()),
             'foreign_frame_exclusions':sum(r=='crop_contains_plate_frame_or_foreign_stroke' for r in reasons.values()),
             'excluded_for_coverage_uncertainty':len(result)-sum(result.values())}
    prep.save_json(dest,{'signature':key,'curation_signature':receipt['signature'],'samples':result,'reasons':reasons,'summary':summary})
    return summary


def scene_links(cfg=None):
    """Gom bảo thủ cảnh rất gần; không suy ra hai nhãn là cùng biển."""
    cfg=cfg or prep.config();settings=curation.policy()
    path=prep.work(cfg)/'grouping_links.json'
    old=prep.read_json(path) if path.exists() else {'source_sha256':cfg['source_sha256'],'links':[]}
    if old['source_sha256']!=cfg['source_sha256']:raise ValueError('Liên kết nhóm thuộc nguồn khác')
    if old.get('scene_hash_distance')==settings['maximum_scene_hash_distance']:
        return {'new_near_scene_links':0,'total_grouping_links':len(old['links'])}
    rows=prep.inventory(cfg)['images']
    parent=prep.plan(cfg);group={r['sample_id']:r['group_id'] for r in parent['images']}
    p=np.array([r['full_phash'] for r in rows],np.uint64)
    d=np.array([r['full_dhash'] for r in rows],np.uint64)
    links=[];limit=settings['maximum_scene_hash_distance']
    for start in range(0,len(rows),128):
        distances=np.bitwise_count(p[start:start+128,None]^p[None,:])
        a,b=np.nonzero(distances<=limit);a+=start
        keep=b>a;a,b=a[keep],b[keep]
        ds=np.bitwise_count(d[a]^d[b]);keep=ds<=limit
        for i,j in zip(a[keep],b[keep]):
            left,right=rows[int(i)],rows[int(j)]
            if group[left['sample_id']]==group[right['sample_id']]:continue
            links.append({'left':left['sample_id'],'right':right['sample_id'],
                          'left_sha256':left['image_sha256'],'right_sha256':right['image_sha256'],
                          'kind':'conservative_near_scene','phash_distance':int(distances[i-start,j]),
                          'dhash_distance':int((int(d[i])^int(d[j])).bit_count())})
    unique={(r['kind'],*sorted([r['left'],r['right']])):r for r in old['links']+links}
    prep.save_json(path,{**old,'scene_hash_distance':limit,'links':list(unique.values())})
    return {'new_near_scene_links':len(links),'total_grouping_links':len(unique)}


_ZIP=None


def _pixel_worker_init(path):
    global _ZIP
    cv2.setNumThreads(1);_ZIP=zipfile.ZipFile(path)


def _decoded_pixel_hash(payload):
    bgr=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    return hashlib.sha256(str((rgb.shape[1],rgb.shape[0])).encode()+rgb.tobytes()).hexdigest()


def _pixel_worker(argument):
    row,decision=argument
    image=Image.fromarray(prep.read_plate(row,_ZIP))
    hashes=[_decoded_pixel_hash(encoded_jpeg(image))]
    for obj in decision['objects']:
        hashes.append(_decoded_pixel_hash(encoded_jpeg(rectify_crop(image,obj['points'],preserve_text_order=True))))
    return {'sample_id':row['sample_id'],'hashes':hashes,
            'labels':[''.join(o['transcription'] for o in decision['objects'])]+[o['transcription'] for o in decision['objects']]}


def pixel_links(cfg=None):
    """Gom cả REC trùng pixel trước khi chốt split, không chỉ so ảnh toàn biển."""
    cfg=cfg or prep.config();decisions=prep.read_decisions(cfg);planned=prep.plan(cfg)
    rows=[r for r in planned['images'] if decisions.get(r['sample_id'],{}).get('action')=='approve']
    by_id={r['sample_id']:r for r in planned['images']}
    key=prep.signature([cfg['source_sha256'],inspect.getsource(encoded_jpeg),inspect.getsource(_pixel_worker),cv2.__version__,
                        [(r['sample_id'],decisions[r['sample_id']]['objects']) for r in rows]])
    dest=prep.work(cfg)/'selection_pixels.json'
    if dest.exists() and prep.read_json(dest)['signature']==key:
        results=prep.read_json(dest)['images']
    else:
        with ProcessPoolExecutor(max_workers=curation.policy()['workers'],initializer=_pixel_worker_init,
                initargs=(str(prep.ROOT/cfg['source_zip']),)) as pool:
            results=list(pool.map(_pixel_worker,[(r,decisions[r['sample_id']]) for r in rows],chunksize=32))
        prep.save_json(dest,{'signature':key,'images':results})
    seen={};links=[];labeled={};conflicts=[]
    for result in results:
        sid=result['sample_id']
        for index,(digest,label) in enumerate(zip(result['hashes'],result['labels'])):
            role='det' if index==0 else 'rec';lkey=(role,digest)
            if lkey in labeled and labeled[lkey][1]!=label:
                conflicts.append({'left':labeled[lkey][0],'right':sid,'role':role,'pixel_sha256':digest,
                                  'labels':[labeled[lkey][1],label]})
            else:labeled[lkey]=(sid,label)
            if digest in seen and seen[digest]!=sid:
                other=seen[digest]
                links.append({'left':other,'right':sid,'left_sha256':by_id[other]['image_sha256'],
                    'right_sha256':by_id[sid]['image_sha256'],'kind':'shared_exact_exported_pixels','pixel_sha256':digest})
            else:seen[digest]=sid
    path=prep.work(cfg)/'grouping_links.json'
    old=prep.read_json(path) if path.exists() else {'source_sha256':cfg['source_sha256'],'links':[]}
    unique={(r['kind'],*sorted([r['left'],r['right']])):r for r in old['links']+links}
    prep.save_json(path,{**old,'links':list(unique.values())})
    receipt=prep.read_json(prep.work(cfg)/'latest_curation.json')
    conflict_path=prep.work(cfg)/'pixel_conflicts.json'
    previous=prep.read_json(conflict_path) if conflict_path.exists() else {}
    affected=previous.get('samples',{}) if previous.get('curation_signature')==receipt['signature'] else {}
    for pair in conflicts:
        for field in ('left','right'):affected[pair[field]]=by_id[pair[field]]['image_sha256']
    old_conflicts=previous.get('conflicts',[]) if previous.get('curation_signature')==receipt['signature'] else []
    unique_conflicts={(r['role'],r['pixel_sha256'],*sorted([r['left'],r['right']])):r for r in old_conflicts+conflicts}
    prep.save_json(conflict_path,{'curation_signature':receipt['signature'],'samples':affected,
                                 'conflicts':list(unique_conflicts.values())})
    return {'checked_images':len(rows),'shared_pixel_links':len(links),'conflicting_samples':len(affected)}


def verify_automatic_evidence(cfg=None):
    cfg=cfg or prep.config();decisions=prep.read_decisions(cfg)
    automatic={sid:d for sid,d in decisions.items() if d.get('review_kind','').startswith('automatic')}
    if not automatic:return
    receipt=prep.read_json(prep.work(cfg)/'latest_curation.json')
    if receipt['source_sha256']!=cfg['source_sha256'] or receipt['policy']!=curation.policy():
        raise ValueError('Nguồn/tiêu chí khác bằng chứng đã chốt')
    records=prep.read_proposal_ledger(prep.ROOT/receipt['journal'])
    guard=prep.read_json(prep.work(cfg)/'repair_guard.json')
    family=prep.read_json(prep.work(cfg)/'family_anchors.json')
    conflict_path=prep.work(cfg)/'pixel_conflicts.json'
    conflicting=prep.read_json(conflict_path).get('samples',{}) if conflict_path.exists() else {}
    if guard['curation_signature']!=receipt['signature']:raise ValueError('Kiểm nét chữ thuộc lượt khác')
    for sid,d in automatic.items():
        record=records.get(sid)
        if (not record or d['curation_signature']!=receipt['signature']
                or d['image_sha256']!=record['image_sha256'] or d['evidence_sha256']!=prep.signature(record)):
            raise ValueError('Quyết định tự động không khớp bằng chứng: '+sid)
        if d['action']=='approve' and d['objects']!=record['objects']:
            raise ValueError('Box khác bằng chứng đã đối chiếu')
        if d['action']=='approve' and sid in conflicting:
            raise ValueError('Ảnh đầu vào có nhãn mâu thuẫn')
        if d['action']=='approve' and not guard['samples'].get(sid,False):
            raise ValueError('Crop đã bị chặn do không chứng minh được đủ nét')
        if d['action']=='approve' and record['status'] not in ('strict_corroboration','family_corroboration_candidate'):
            raise ValueError('Nhãn nguồn chưa đủ bằng chứng đối chiếu')
        if d['action']=='approve' and d['evidence_kind']=='two_crop_views' and not label_evidence_flags(record,receipt['policy'])[0]:
            raise ValueError('Không đủ hai vùng đối chiếu tin cậy')
        if d['action']=='approve' and d['evidence_kind']=='distinct_source_photos':
            support=d.get('supporting_samples',[])
            if len(support)<receipt['policy']['family_minimum_distinct_photos']:
                raise ValueError('Thiếu ảnh đối chiếu cùng biển')
            photos={r['sample_id']:r for r in family['anchors'][record['text']]}
            if len(distinct_photo_anchors(support,photos))<receipt['policy']['family_minimum_distinct_photos']:
                raise ValueError('Các ảnh đối chiếu không đủ khác nhau')
            if not label_evidence_flags(record,receipt['policy'])[1]:raise ValueError('Crop đích không khớp nguồn')
            if any(records[s]['text']!=record['text'] or not label_evidence_flags(records[s],receipt['policy'])[2]
                   for s in support):
                raise ValueError('Bằng chứng cùng biển không khớp nhãn')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('scenes','guard','decisions','pixels'))
    args=parser.parse_args()
    print({'scenes':scene_links,'guard':guard_repaired,'decisions':finalize_decisions,'pixels':pixel_links}[args.action](),flush=True)
