"""Inference about images, groups, repeat timing and training seeds stays separate."""
from collections import defaultdict
import math
from pathlib import Path
import statistics

import numpy as np

from .common import ROOT,read,save,config


def all_success_lower(n,alpha=.05):
    if n<=0:raise ValueError('No independent units')
    return 100*math.exp(math.log(alpha/2)/n)


def holm(pvalues):
    ordered=sorted(pvalues,key=pvalues.get);adjusted={};previous=0.
    for rank,key in enumerate(ordered):
        previous=max(previous,min(1.,(len(ordered)-rank)*pvalues[key]));adjusted[key]=previous
    return adjusted


def statistics_for_records(records,groups,draws=5000):
    from scripts.vietlpr_paper_benchmark import clustered_interval
    from ocr.metrics import text_scores
    scores=text_scores([r['prediction'] for r in records],[r['GT'] for r in records])
    ci=clustered_interval(records,groups,draws)
    if scores['correct']==scores['samples']:
        # Ordinary nonparametric bootstrap degenerates at the boundary. The
        # group-level exact bound targets P(all frames in a new group correct),
        # not micro plate accuracy. Keep the different estimands explicit.
        ci.update(ACC_95CI=None,CER_95CI=None,
            boundary_status='Zero errors observed; empirical bootstrap is degenerate and not used as a population uncertainty interval.',
            group_all_frames_correct_95CI=[all_success_lower(len(set(groups))),100.],
            group_interval_assumption='Independent exchangeable groups; endpoint is all frames in a group correct.',
            iid_image_accuracy_95CI_sensitivity=[all_success_lower(len(records)),100.],
            iid_sensitivity_assumption='Independent images, which is not the primary assumption for correlated frames.')
    return {**scores,**ci}


def paired_comparisons(prediction_map,groups,draws):
    from scripts.vietlpr_paper_benchmark import paired_interval
    reference=prediction_map['VietLPR_v1'];exact={};pairs={}
    if any(len(value)!=len(groups) for value in prediction_map.values()):raise ValueError('Paired records/group lengths differ')
    for name,other in prediction_map.items():
        if name=='VietLPR_v1':continue
        pairs[name]=paired_interval(reference,other,groups,draws)
        paired=defaultdict(lambda:[True,True])
        for a,b,g in zip(reference,other,groups):
            if (a['image'],a['GT'])!=(b['image'],b['GT']):raise ValueError('Unpaired scientific-release rows')
            paired[g][0]&=a['prediction']==a['GT'];paired[g][1]&=b['prediction']==b['GT']
        a=sum(x and not y for x,y in paired.values());b=sum(y and not x for x,y in paired.values());n=a+b
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n) if n else 1.
        exact[name]={'viet_only_groups':a,'other_only_groups':b,'two_sided_p':p,'estimand':'whole-group success, not micro plate accuracy'}
    adjusted=holm({k:v['two_sided_p'] for k,v in exact.items()})
    for name in exact:exact[name]['holm_adjusted_p']=adjusted[name]
    return {'paired_micro_group_bootstrap':pairs,'whole_group_paired_tests':exact,
        'interval_scope':'Exploratory percentile intervals; Holm correction applies to the separate whole-group tests, not these micro intervals.'}


def run(folder):
    import json
    cfg=config();base=folder/'B0';manifest=read(base/'manifest.json');records=[json.loads(s) for s in (ROOT/cfg['dataset']/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    mapping={r['det_image']:r['group_id'] for r in records};results=[];prediction_map={};groups=[]
    for model in cfg['models']:
        passes=[read(base/'passes'/model/f'round_{i+1}.json') for i in range(5)]
        first=passes[0]['details'];groups=[mapping[r['image']] for r in first];prediction_map[model]=first
        if any([(r['image'],r['GT'],r['prediction']) for r in p['details']]!=[(r['image'],r['GT'],r['prediction']) for r in first] for p in passes):raise ValueError('Unstable B0 predictions')
        score=statistics_for_records(first,groups,cfg['bootstrap_draws'])
        means=[statistics.mean(r['time_ms'] for r in p['details']) for p in passes]
        score.update(Model=model,Speed=statistics.mean(means),Speed_std=statistics.stdev(means),
            p50_ms=float(np.median([r['time_ms'] for p in passes for r in p['details']])),
            p95_ms=float(np.percentile([r['time_ms'] for p in passes for r in p['details']],95)),
            speed_sd_estimand='SD of five per-pass mean latencies; not training seed variability.')
        results.append(score)
    comparisons=paired_comparisons(prediction_map,groups,cfg['bootstrap_draws'])
    source=read(ROOT/'runs/ocr_vnlp/research/paper_vietlpr/research_complete.json');seeds={}
    for recipe in set(r['recipe'] for r in source['results']):
        rows=[r for r in source['results'] if r['recipe']==recipe]
        seeds[recipe]={'split':'val','results':[{k:r[k] for k in ['seed','scores']} for r in rows],
            'mean_sd':{metric:{'mean':statistics.mean(r['scores'][metric] for r in rows),'sd':statistics.stdev(r['scores'][metric] for r in rows) if len(rows)>1 else None} for metric in ['ACC','CER']}}
    report={'B0_results_with_corrected_uncertainty':results,**comparisons,
        'training_seed_results':seeds,'test_reuse':'Repeated evaluation; not a single-use untouched holdout.',
        'training_budget':'Unequal across families; existing LR trials are not independent training seeds.',
        'claim':'Exploratory inference conditional on this selected corpus; no general population guarantee.'}
    save(folder/'statistics_audit.json',report);return report
