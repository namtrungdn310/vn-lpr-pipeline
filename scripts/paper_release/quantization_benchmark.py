"""Formal five-pass timing for genuine mixed-precision VietLPR variants."""
import argparse
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

from .common import ROOT,read,save,sha,state,config,cpu,pipeline,memory


def worker(folder,name,index):
    import psutil
    from ocr.data import read_split,image,split_signature
    from .measurement import measure_progress
    from scripts.vietlpr_paper_benchmark import quiet_power
    from ocr import cpu_protocol
    from .benchmark import validate_execution,validate_selection
    cfg=config();context=cpu();memory(folder);validate_execution(folder)
    registry=read(folder/'quantization_registry.json');validate_selection(folder,registry);spec=registry[name]
    rows=read_split(ROOT/cfg['dataset'],'test','det');val=read_split(ROOT/cfg['dataset'],'val','det')
    if split_signature(rows)!=read(folder/'B0/manifest.json')['test_signature']:raise ValueError('Quantization test identity changed')
    pixels=[image(r['path']) for r in rows];infer=pipeline(spec,4);power=quiet_power()
    prior=len(list((folder/'quantization_passes').glob('*/round_*.json')))
    model_prior=len(list((folder/'quantization_passes'/name).glob('round_*.json')))
    def progress(done,total):
        state(folder,'quantization_benchmark',prior*total+done,len(registry)*cfg['benchmark_rounds']*total,model=name,round=index+1,
            unit='inference_images',completed_saved_passes=prior,images_in_current_pass=done,images_per_pass=total,
            model_progress_percent=round(100*(model_prior*total+done)/(cfg['benchmark_rounds']*total),2))
    predictions,times,_=measure_progress(infer,pixels,image(val[0]['path']),read(folder/'B0/manifest.json')['parameters'],cfg['seed']+index,progress=progress)
    if power!=quiet_power():raise ValueError('Quantization power changed')
    cpu_protocol.check(context)
    save(folder/'quantization_passes'/name/f'round_{index+1}.json',{'model':name,'round':index,'registry_sha256':sha(folder/'quantization_registry.json'),
        'details':[{'image':r['relative'],'GT':r['text'],'prediction':p,'time_ms':t} for r,p,t in zip(rows,predictions,times)]})


def run(folder):
    import json
    from .statistics import statistics_for_records
    cfg=config();registry=read(folder/'quantization_registry.json');orders=[]
    for index in range(cfg['benchmark_rounds']):
        names=list(registry);random.Random(cfg['seed']+index).shuffle(names);orders.append(names)
    save(folder/'quantization_benchmark_manifest.json',{'registry_sha256':sha(folder/'quantization_registry.json'),'orders':orders,
        'execution_manifest_sha256':sha(folder/'execution_manifest.json'),
        'test_used_for_selection':False,'scope':'Same whole-plate CPU protocol as seven-model FP32 benchmark; quality gates frozen on validation.'})
    for index,names in enumerate(orders):
        for name in names:
            if (folder/'quantization_passes'/name/f'round_{index+1}.json').exists():continue
            state(folder,'quantization_benchmark',len(list((folder/'quantization_passes').glob('*/round_*.json'))),len(registry)*cfg['benchmark_rounds'],model=name,round=index+1)
            command=[str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-u','-B','-m','scripts.paper_release.quantization_benchmark','--folder',str(folder),'--name',name,'--round',str(index)]
            with (folder/'quantization_benchmark.log').open('ab') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    mapping={r['det_image']:r['group_id'] for r in (json.loads(line) for line in (ROOT/cfg['dataset']/'samples.jsonl').read_text(encoding='utf-8').splitlines())}
    results=[]
    for name,spec in registry.items():
        passes=[read(folder/'quantization_passes'/name/f'round_{i+1}.json') for i in range(cfg['benchmark_rounds'])];first=passes[0]['details']
        for value in passes:
            if value['registry_sha256']!=sha(folder/'quantization_registry.json'):raise ValueError('Quantization benchmark provenance differs')
            if [(r['image'],r['GT'],r['prediction']) for r in value['details']]!=[(r['image'],r['GT'],r['prediction']) for r in first]:raise ValueError('Quantization predictions vary across passes')
            if any(not math.isfinite(r['time_ms']) or r['time_ms']<=0 for r in value['details']):raise ValueError('Invalid quantization timing')
        means=[statistics.mean(r['time_ms'] for r in value['details']) for value in passes];speed=statistics.mean(means)
        results.append({'variant':name,**statistics_for_records(first,[mapping[r['image']] for r in first],cfg['bootstrap_draws']),
            'Speed':speed,'Speed_std':statistics.stdev(means),'FPS':1000/speed,'validation_quality_gate':spec['quality_gate'],'precision_scope':spec['precision_scope']})
    save(folder/'quantization_test_results.json',{'results':results,'FP32':[r for r in read(folder/'results.json') if r['Model']=='VietLPR_v1'][0],
        'scope':'Repeated current test; no candidate chosen using test quality. Main seven-model table remains FP32.'})
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--name',required=True);p.add_argument('--round',type=int,required=True);a=p.parse_args();worker(a.folder,a.name,a.round)
