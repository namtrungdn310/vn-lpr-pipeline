"""Descriptive paired image-bootstrap on val; never a checkpoint selector."""
import numpy as np
from scripts.yolo_capacity_common import folder,baseline,read,save,sha
from scripts.detection_paper.metrics import iou,average_precision


def prepare(records):
    confidence=[];correct=[];image_ids=[]
    for index,row in enumerate(records):
        preds=sorted(row['predictions'],key=lambda p:-p['confidence'])[:300]
        flags=np.zeros((len(preds),10),bool)
        for column,threshold in enumerate(np.arange(.5,.951,.05)):
            used=set()
            for order,pred in enumerate(preds):
                overlap,target=max(((iou(gt,pred['quad']),j) for j,gt in enumerate(row['gt']) if j not in used),default=(0.,-1))
                if target>=0 and overlap+1e-12>=threshold:flags[order,column]=True;used.add(target)
        confidence.extend(p['confidence'] for p in preds);correct.extend(flags);image_ids.extend([index]*len(preds))
    order=np.argsort(-np.asarray(confidence),kind='stable')
    return np.asarray(correct,dtype=float)[order],np.asarray(image_ids)[order],np.array([len(r['gt']) for r in records])


def weighted_AP(prepared,weights):
    correct,images,gt=prepared;weight=weights[images];keep=weight>0;weight=weight[keep,None];correct=correct[keep]
    total=float(gt@weights)
    if not total:raise ValueError('No GT in bootstrap draw')
    tp=np.cumsum(correct*weight,axis=0);fp=np.cumsum((1-correct)*weight,axis=0)
    if not len(tp):return np.zeros(10)
    recall=tp/total;precision=tp/np.maximum(tp+fp,1)
    precision=np.maximum.accumulate(precision[::-1],axis=0)[::-1]
    ap=[]
    for k in range(10):
        position=np.searchsorted(recall[:,k],np.linspace(0,1,101),side='left');valid=position<len(tp)
        ap.append(100*float(precision[position[valid],k].sum()/101))
    return np.asarray(ap)


def run():
    p=folder();selection=read(p/'selection.json');trials=[r for r in selection['trials'] if r['size']==640]
    best=max(trials,key=lambda r:(r['AP50_95'],r['recall'],r['AP50']))
    paths=[baseline()/'models/fp32/val.json',p/'exports'/best['name']/'val.json']
    values=[read(x) for x in paths];records=[v['records'] for v in values]
    if [(r['id'],r['image_sha256'],r['gt']) for r in records[0]]!=[(r['id'],r['image_sha256'],r['gt']) for r in records[1]]:
        raise ValueError('Paired image identities or GT differ')
    prepared=[prepare(r) for r in records];n=len(records[0]);ones=np.ones(n)
    for value,ready in zip(values,prepared):
        expected=[x['AP'] for x in value['AP']['per_threshold']]
        if not np.allclose(weighted_AP(ready,ones),expected,atol=1e-10,rtol=0):raise ValueError('Bootstrap AP differs from frozen evaluator')
    rng=np.random.default_rng(20261210);draws=[]
    for _ in range(2000):
        weights=rng.multinomial(n,np.full(n,1/n));draws.append([weighted_AP(v,weights).mean() for v in prepared])
    draws=np.asarray(draws);delta=draws[:,1]-draws[:,0]
    result={'status':'complete','split':'val','candidate':best['name'],'paired_images':n,'draws':2000,'seed':20261210,
        'baseline_AP50_95':values[0]['AP']['AP50_95'],'candidate_AP50_95':values[1]['AP']['AP50_95'],
        'observed_delta_pp':values[1]['AP']['AP50_95']-values[0]['AP']['AP50_95'],
        'paired_delta_95pct_percentile_interval_pp':np.quantile(delta,[.025,.975]).tolist(),
        'selection_adjusted':False,'fresh_holdout_claimed':False,'used_for_checkpoint_selection':False,
        'method':'Paired image case-weight bootstrap; fixed per-image confidence-ranked matches and deterministic confidence ties.',
        'limitation':'Descriptive validation uncertainty after selection; not independent confirmation of a selected improvement or a model ceiling.',
        'receipts_sha256':{str(path):sha(path) for path in paths},'code_sha256':sha(__file__)}
    save(p/'validation_uncertainty.json',result);return result


if __name__=='__main__':print(run())
