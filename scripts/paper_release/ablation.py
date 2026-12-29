"""Pure geometry intervention and documented historical seed evidence."""
from pathlib import Path

from .common import ROOT,read,save,config,pipeline,cpu,state


def run(folder):
    from ocr.data import read_split,image
    from ocr.metrics import text_scores
    cfg=config();cpu();rows=read_split(ROOT/cfg['dataset'],'val','det');historical=ROOT/'runs/ocr_vnlp/VietLPR_v1'
    predictions={}
    for adapter in ['canonical','geometry']:
        path=folder/'ablation'/f'historical_same_weights_{adapter}.json'
        if path.exists():predictions[adapter]=read(path);continue
        infer=pipeline({'directory':str(historical),'adapter':adapter},4);records=[]
        for i,row in enumerate(rows):
            records.append({'relative':row['relative'],'reference':row['text'],'prediction':infer(image(row['path']))['text']})
            if i%200==0:state(folder,'geometry_ablation',i,len(rows),adapter=adapter)
        value={'adapter':adapter,'same_weight_directory':str(historical),'scores':text_scores([r['prediction'] for r in records],[r['text'] for r in rows]),'records':records}
        save(path,value);predictions[adapter]=value
    result={'geometry_only_same_weights':{k:v['scores'] for k,v in predictions.items()},
        'optimized_selection':read(folder/'selected_registry.json')['VietLPR_v1'],
        'seed_evidence':read(folder/'statistics_audit.json')['training_seed_results'],
        'attribution_limits':'Geometry comparison holds weights fixed. Historical-to-optimized training comparison changes weights and possibly seeds/schedule; it is not a controlled causal estimate of each training change.',
        'architecture_claim':'The main selected VietLPR retains the original architecture. FPN64 is a historical research ablation, not an extra main-table model.',
        'additional_training_trials':0,'test_used':False}
    save(folder/'ablation_report.json',result);return result
