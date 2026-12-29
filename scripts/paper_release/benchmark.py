"""Current-test repeated evaluation and v2 supplementary regression, selected on val."""
import argparse
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import os
import time

from .common import ROOT,read,save,sha,state,config,pipeline,cpu,memory,sources,POLICY


def validate_execution(folder):
    manifest=read(folder/'execution_manifest.json')
    if manifest['sources']!=sources() or manifest['policy_sha256']!=sha(POLICY):raise ValueError('Scientific-release sources/policy changed after snapshot')
    from ocr.adaptation.benchmark import environment
    from scripts.vietlpr_paper_benchmark import quiet_power
    frozen=read(folder/'benchmark_manifest.json')
    if frozen['execution_manifest_sha256']!=sha(folder/'execution_manifest.json'):raise ValueError('Benchmark execution snapshot changed')
    if frozen['environment']!=environment() or frozen['power']!=quiet_power():raise ValueError('Scientific-release benchmark environment/power changed')


def validate_selection(folder,models):
    from ocr.data import read_split,split_signature
    from ocr.metrics import text_scores
    cfg=config();rows=read_split(ROOT/cfg['dataset'],'val','det')
    for model,spec in models.items():
        for name,expected in spec['release_artifacts'].items():
            if sha(Path(spec['directory'])/'onnx'/name)!=expected:raise ValueError('Release source graph changed: '+model)
        ledger=read(spec['release_validation_ledger'])
        if sha(spec['release_validation_ledger'])!=spec['release_validation_ledger_sha256'] or ledger['val_signature']!=split_signature(rows):raise ValueError('Release validation ledger changed')
        for i,row in enumerate(rows):
            if (ledger['rows'][str(i)]['relative'],ledger['rows'][str(i)]['reference'])!=(row['relative'],row['text']):raise ValueError('Release validation ordering/labels changed')
        score=text_scores([ledger['rows'][str(i)]['prediction'] for i in range(len(rows))],[r['text'] for r in rows])
        if score!=spec['validation_scores']:raise ValueError('Release selected score differs')
        rec=spec.get('release_recipe',{}).get('recognizer')
        if rec:
            for name,expected in spec['recognizer_artifacts'].items():
                if sha(Path(rec['folder'])/name)!=expected:raise ValueError('Official recognizer changed')


def worker(folder,model,round_index,supplement=False):
    import cv2,psutil
    from ocr.data import read_split,image,split_signature
    from .measurement import measure_progress
    from scripts.vietlpr_paper_benchmark import quiet_power
    cfg=config();context=cpu();memory(folder);validate_execution(folder);models=read(folder/'selected_registry.json');validate_selection(folder,models)
    infer=pipeline(models[model],4);val=read_split(ROOT/cfg['dataset'],'val','det')
    if supplement:
        values=read(folder/'supplementary/accepted.json');rows=[{'path':Path(r['path']),'text':r['reference'],'relative':r['relative'],'group_id':r['group_id']} for r in values]
    else:
        rows=read_split(ROOT/cfg['dataset'],'test','det')
        if split_signature(rows)!=read(folder/'B0/manifest.json')['test_signature']:raise ValueError('Current test differs from frozen B0 test')
    if not rows:
        save(folder/'supplementary'/f'{model}.json',{'status':'no_eligible_nonoverlapping_rows','details':[]});return
    pixels=[image(r['path']) for r in rows];warm=image(val[0]['path']);parameters=read(folder/'B0/manifest.json')['parameters'];power=quiet_power()
    if power['ac'] is False:raise ValueError('Benchmark requires AC')
    if supplement:
        prior=sum((folder/'supplementary'/f'{name}.json').exists() for name in models);total_passes=len(models);phase='v2_supplementary';model_prior=0;model_passes=1
    else:
        prior=len(list((folder/'passes').glob('*/round_*.json')));total_passes=len(models)*cfg['benchmark_rounds'];phase='benchmark'
        model_prior=len(list((folder/'passes'/model).glob('round_*.json')));model_passes=cfg['benchmark_rounds']
    def progress(done,total):
        state(folder,phase,prior*total+done,total_passes*total,model=model,round=round_index+1,
            unit='inference_images',completed_saved_passes=prior,images_in_current_pass=done,images_per_pass=total,
            model_progress_percent=round(100*(model_prior*total+done)/(model_passes*total),2))
    predicted,times,before=measure_progress(infer,pixels,warm,parameters,cfg['seed']+round_index,
        lambda:{'power':quiet_power(),'cpu_percent':psutil.cpu_percent(1),'time':time.time()},progress)
    if quiet_power()!=power:raise ValueError('Power state changed during benchmark')
    from ocr import cpu_protocol
    cpu_protocol.check(context)
    path=folder/'supplementary'/f'{model}.json' if supplement else folder/'passes'/model/f'round_{round_index+1}.json'
    save(path,{'status':'complete','model':model,'round':round_index,'selection_sha256':sha(folder/'selected_registry.json'),'power':power,'before':before,
        'details':[{'image':r['relative'],'GT':r['text'],'prediction':p,'time_ms':t,'group_id':r.get('group_id')} for r,p,t in zip(rows,predicted,times)]})


def collect(folder):
    import numpy as np
    from .statistics import statistics_for_records,paired_comparisons
    cfg=config();models=read(folder/'selected_registry.json');groupmap={}
    for line in (ROOT/cfg['dataset']/'samples.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line);groupmap[row['det_image']]=row['group_id']
    result=[];prediction_map={}
    for model,spec in models.items():
        passes=[read(folder/'passes'/model/f'round_{i+1}.json') for i in range(cfg['benchmark_rounds'])];reference=passes[0]['details']
        prediction_map[model]=reference
        for p in passes:
            if p['selection_sha256']!=sha(folder/'selected_registry.json'):raise ValueError('Benchmark selection provenance differs')
            if [(x['image'],x['GT'],x['prediction']) for x in p['details']]!=[(x['image'],x['GT'],x['prediction']) for x in reference]:raise ValueError('Nondeterministic final predictions')
            if any(not math.isfinite(x['time_ms']) or x['time_ms']<=0 for x in p['details']):raise ValueError('Invalid final timing')
        means=[statistics.mean(x['time_ms'] for x in p['details']) for p in passes];speed=statistics.mean(means)
        scores=statistics_for_records(reference,[groupmap[x['image']] for x in reference],cfg['bootstrap_draws'])
        result.append({'Model':model,**scores,'Speed':speed,'Speed_std':statistics.stdev(means),'FPS':1000/speed,
            'p50_ms':float(np.median([x['time_ms'] for p in passes for x in p['details']])),
            'p95_ms':float(np.percentile([x['time_ms'] for p in passes for x in p['details']],95)),
            'round_mean_ms':means,'recipe':spec.get('release_recipe',{}),'source_directory':spec['directory']})
    slowest=max(x['Speed'] for x in result);result.sort(key=lambda x:(-x['ACC'],x['CER']))
    for i,x in enumerate(result,1):x.update(Rank=i,Speedup=slowest/x['Speed'])
    save(folder/'results.json',result)
    save(folder/'paired_statistics.json',paired_comparisons(prediction_map,[groupmap[x['image']] for x in prediction_map['VietLPR_v1']],cfg['bootstrap_draws']))
    text='| Rank | Model | ACC (%) | CER (%) | Speed ± SD (ms/ảnh) | FPS | Speedup |\n|---:|---|---:|---:|---:|---:|---:|\n'
    for x in result:text+=f"| {x['Rank']} | {x['Model']} | {x['ACC']:.4f} | {x['CER']:.4f} | {x['Speed']:.3f} ± {x['Speed_std']:.3f} | {x['FPS']:.2f} | {x['Speedup']:.2f}× |\n"
    text+='\nFP32, i5-14600K, bốn lõi vật lý, batch 1, năm vòng. Ảnh crop biển → chuỗi ký tự; không gồm YOLO, đọc file hoặc khởi tạo model. Speedup lấy pipeline chậm nhất làm chuẩn 1. Test hiện tại là đánh giá lặp lại trên tập VNLP đã tuyển chọn; v2 là kiểm chứng bổ sung từng được dùng trong phát triển. Không khẳng định test hoàn toàn mới, ngân sách train ngang nhau hoặc tối ưu toàn cục.\n'
    (folder/'seven_models.md').write_text(text,encoding='utf-8')
    return result


def run(folder):
    cfg=config();models=read(folder/'selected_registry.json');validate_selection(folder,models)
    from ocr.adaptation.benchmark import environment
    from ocr.adaptation.common import check_fp32
    from scripts.vietlpr_paper_benchmark import quiet_power
    for spec in models.values():
        for graph in (Path(spec['directory'])/'onnx').glob('*.onnx'):check_fp32(graph)
        recognizer=spec.get('release_recipe',{}).get('recognizer')
        if recognizer:check_fp32(Path(recognizer['folder'])/'onnx/rec.onnx')
    orders=[]
    for i in range(cfg['benchmark_rounds']):
        names=list(models);random.Random(cfg['seed']+i).shuffle(names);orders.append(names)
    value={'selected_registry_sha256':sha(folder/'selected_registry.json'),'orders':orders,'parameters':read(folder/'B0/manifest.json')['parameters'],
        'execution_manifest_sha256':sha(folder/'execution_manifest.json'),
        'environment':environment(),'cpu_protocol':cpu(),'power':quiet_power(),
        'repeated_current_test':True,'supplementary_prior_development_use':True,'test_used_for_selection':False}
    manifest_path=folder/'benchmark_manifest.json'
    if manifest_path.exists():
        if read(manifest_path)!=value:raise ValueError('Benchmark resume environment/selection differs')
    else:save(manifest_path,value)
    for index,names in enumerate(orders):
        for model in names:
            if (folder/'passes'/model/f'round_{index+1}.json').exists():continue
            state(folder,'benchmark',len(list((folder/'passes').glob('*/round_*.json'))),35,model=model,round=index+1)
            command=[str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-u','-B','-m','scripts.paper_release.benchmark','worker','--folder',str(folder),'--model',model,'--round',str(index)]
            with (folder/'benchmark.log').open('ab') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    collect(folder)
    for model in models:
        if (folder/'supplementary'/f'{model}.json').exists():continue
        state(folder,'v2_supplementary',model=model)
        command=[str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-u','-B','-m','scripts.paper_release.benchmark','worker','--folder',str(folder),'--model',model,'--round','0','--supplement']
        with (folder/'benchmark.log').open('ab') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,'PYTHONIOENCODING':'utf-8'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker']);p.add_argument('--folder',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--round',type=int,required=True);p.add_argument('--supplement',action='store_true');a=p.parse_args();worker(a.folder,a.model,a.round,a.supplement)
