"""Bounded validation-only inference search; original training budgets preserved."""
import copy
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from .common import ROOT,read,save,sha,state,memory,config,pipeline,cpu


def key(spec):
    return hashlib.sha256(json.dumps({'directory':spec['directory'],'adapter':spec.get('adapter'),'recipe':spec.get('release_recipe',{})},sort_keys=True).encode()).hexdigest()[:16]


def evaluate(folder,model,spec,rows,indices,phase):
    from ocr.data import image,split_signature
    from ocr.metrics import text_scores
    work=folder/'selection'/model;work.mkdir(parents=True,exist_ok=True);path=work/f'{phase}_{key(spec)}.json'
    ledger=read(path) if path.exists() else {'spec':spec,'val_signature':split_signature(rows),'rows':{}}
    if ledger['val_signature']!=split_signature(rows) or ledger['spec']!=spec:raise ValueError('Validation candidate identity changed')
    baseline_path=work/f'baseline_{key(spec)}.json'
    if phase!='baseline' and baseline_path.exists() and not all(str(i) in ledger['rows'] for i in indices):
        baseline=read(baseline_path)
        if baseline['val_signature']!=ledger['val_signature'] or baseline['spec']!=spec:raise ValueError('Baseline reuse identity changed')
        if all(str(i) in baseline['rows'] for i in indices):
            # This is the very same deterministic baseline, freshly replayed
            # over full validation. Subsetting its saved observations avoids
            # repeating that expensive baseline at each screening stage.
            ledger['rows'].update({str(i):baseline['rows'][str(i)] for i in indices})
            ledger['baseline_reuse']={'path':str(baseline_path),'sha256':sha(baseline_path),'same_spec_and_validation':True}
            save(path,ledger)
    if not all(str(i) in ledger['rows'] for i in indices):
        memory(folder);infer=pipeline(spec,4)
        for n,index in enumerate(indices):
            if str(index) in ledger['rows']:continue
            if n%20==0:memory(folder)
            row=rows[index];pixels=image(row['path']);begin=time.perf_counter_ns();value=infer(pixels);elapsed=(time.perf_counter_ns()-begin)/1e6
            ledger['rows'][str(index)]={'relative':row['relative'],'reference':row['text'],'prediction':value['text'],'time_ms':elapsed}
            if n%16==0 or n+1==len(indices):save(path,ledger);state(folder,'validation_'+phase,n+1,len(indices),model=model,candidate=key(spec))
        del infer;gc.collect()
    scores=text_scores([ledger['rows'][str(i)]['prediction'] for i in indices],[rows[i]['text'] for i in indices])
    return {'spec':spec,'scores':scores,'mean_ms':statistics.mean(ledger['rows'][str(i)]['time_ms'] for i in indices),'ledger':str(path),'ledger_sha256':sha(path)}


def ordered(values):
    maximum=max(v['scores']['correct'] for v in values)
    near=sorted([v for v in values if v['scores']['correct']>=maximum-1],key=lambda v:(v['scores']['CER'],-v['scores']['ACC'],v['mean_ms']))
    return near+sorted([v for v in values if v['scores']['correct']<maximum-1],key=lambda v:(-v['scores']['ACC'],v['scores']['CER']))


def improves(best,baseline):
    difference=best['scores']['correct']-baseline['scores']['correct']
    if difference>1:return True
    if abs(difference)<=1 and best['scores']['CER']<baseline['scores']['CER']:return True
    if difference>0 and best['scores']['CER']==baseline['scores']['CER']:return True
    return best['scores']==baseline['scores'] and best['mean_ms']<baseline['mean_ms']*.98


def run(folder):
    from ocr.data import read_split,split_signature
    cfg=config();cpu();base=read(folder/'B0/manifest.json')['models'];rows=read_split(ROOT/cfg['dataset'],'val','det')
    official=read(folder/'official_variants.json') if (folder/'official_variants.json').exists() else []
    selected=copy.deepcopy(base);reports={};indices=random.Random(cfg['seed']).sample(range(len(rows)),cfg['confirmation_samples']);pilot=indices[:cfg['pilot_samples']]
    for model,spec in base.items():
        path=folder/'selection'/model/'result.json'
        if path.exists():
            report=read(path);selected[model]=report['selected'];reports[model]=report;continue
        baseline=evaluate(folder,model,spec,rows,list(range(len(rows))),'baseline')
        if baseline['scores']!=spec['validation_scores']:raise ValueError('B0 full validation cannot be replayed: '+model)
        variants=[spec]
        if model=='CCT_S_VN':
            for mode in ['raw_resize','clahe_only','resize_first_native']:
                candidate=copy.deepcopy(spec);candidate['release_recipe']={'cct_preprocessing':mode};variants.append(candidate)
        if model.startswith('PP-OCR'):
            for maximum in cfg.get('native_max_side_candidates',{}).get(model,[]):
                candidate=copy.deepcopy(spec);candidate['release_recipe']={'det_max_side_limit':maximum};variants.append(candidate)
            recognizers=[None]+[v for v in official if v['model']==model]
            for recognizer in recognizers:
                for resize in cfg['resize_long_candidates']:
                    candidate=copy.deepcopy(spec);candidate.pop('tail_review',None)
                    candidate['release_recipe']={'resize_long':resize}
                    if recognizer:candidate['release_recipe']['recognizer']=recognizer
                    variants.append(candidate)
        variants=list({key(v):v for v in variants}.values())
        if len(variants)==1:
            full=[baseline];first=[];confirmed=[]
        else:
            first=ordered([evaluate(folder,model,v,rows,pilot,'pilot') for v in variants])
            shortlisted=[v['spec'] for v in first[:cfg['confirmation_candidates']]]
            if key(spec) not in [key(v) for v in shortlisted]:shortlisted.append(spec)
            confirmed=ordered([evaluate(folder,model,v,rows,indices,'confirmation') for v in shortlisted])
            finalists=[v['spec'] for v in confirmed if key(v['spec'])!=key(spec)][:cfg['full_validation_candidates']]
            full=[baseline]+[evaluate(folder,model,v,rows,list(range(len(rows))),'fresh_full') for v in finalists]
        best=ordered(full)[0]
        # Preserve the earlier selection unless the declared close-ACC/CER
        # policy improves. Latency can break exact quality ties on validation.
        improved=improves(best,baseline)
        winner=best if improved else baseline;chosen=copy.deepcopy(winner['spec'])
        chosen.update(validation_scores=winner['scores'],release_validation_ledger=winner['ledger'],release_validation_ledger_sha256=winner['ledger_sha256'])
        chosen['release_artifacts']={p.name:sha(p) for p in (Path(chosen['directory'])/'onnx').iterdir() if p.is_file()}
        if 'recognizer' in chosen.get('release_recipe',{}):
            d=Path(chosen['release_recipe']['recognizer']['folder'])
            chosen['recognizer_artifacts']={p.relative_to(d).as_posix():sha(p) for p in [d/'onnx/rec.onnx',d/'source/det/inference.yml',d/'source/rec/inference.yml',d/'export_parity.json']}
        report={'model':model,'baseline':baseline,'full_results':full,'pilot_results':first,'confirmation_results':confirmed,
            'selected':chosen,'improves_or_equal_quality_faster':improved,'selection_split':'val','test_used':False,'additional_training_trials':0,
            'training_gate':'No new train unless a separately specified bounded proposal is accepted. Existing checkpoint-based results do not prove a global optimum.'}
        save(path,report);selected[model]=chosen;reports[model]=report
    save(folder/'selected_registry.json',selected);save(folder/'selection_report.json',reports);return selected
