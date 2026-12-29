"""Locked test evaluation of seven canonical models and VietLPR research variants."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
OUT=ROOT/'runs/ocr_vnlp/research/paper_vietlpr'
BENCH=OUT/'paper_benchmark'

# Evaluation-only amendment, archived before test access; native training is unchanged.
from scripts.vnlp_tail_runtime import install as install_reviewed
install_reviewed()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inference_amendment_path():
    from scripts.vnlp_reduced_workflow import execution_root
    return execution_root()/'inference_review_amendment.json'


def quiet_power():
    import psutil
    battery=psutil.sensors_battery()
    scheme=subprocess.check_output(['powercfg','/getactivescheme'],text=True,creationflags=subprocess.CREATE_NO_WINDOW).strip()
    return {'ac':None if battery is None else bool(battery.power_plugged),'power_scheme':scheme}


def clustered_interval(records,groups,draws=2000):
    """Percentile cluster bootstrap; ratio sums preserve micro CER denominators."""
    import numpy as np
    from ocr.metrics import edit_distance
    unique=sorted(set(groups));index={g:i for i,g in enumerate(unique)}
    totals=np.zeros((len(unique),4),np.float64)
    for row,group in zip(records,groups):
        totals[index[group]] += [row['prediction']==row['GT'],1,edit_distance(row['prediction'],row['GT']),len(row['GT'])]
    rng=np.random.default_rng(20261202); values=[]
    for _ in range(draws):
        total=totals[rng.integers(0,len(unique),len(unique))].sum(axis=0)
        values.append([100*total[0]/total[1],100*total[2]/total[3]])
    ci=np.percentile(values,[2.5,97.5],axis=0)
    return {'ACC_95CI':ci[:,0].tolist(),'CER_95CI':ci[:,1].tolist(),'bootstrap_unit':'dataset group_id','draws':draws}


def paired_interval(first,second,groups,draws=2000):
    import numpy as np
    from ocr.metrics import edit_distance
    unique=sorted(set(groups));index={g:i for i,g in enumerate(unique)};totals=np.zeros((len(unique),4))
    for a,b,g in zip(first,second,groups):
        if (a['image'],a['GT'])!=(b['image'],b['GT']):raise ValueError('Unpaired samples')
        totals[index[g]] += [int(a['prediction']==a['GT'])-int(b['prediction']==b['GT']),1,
            edit_distance(a['prediction'],a['GT'])-edit_distance(b['prediction'],b['GT']),len(a['GT'])]
    rng=np.random.default_rng(20261202);values=[]
    for _ in range(draws):
        total=totals[rng.integers(0,len(unique),len(unique))].sum(axis=0)
        values.append([100*total[0]/total[1],100*total[2]/total[3]])
    ci=np.percentile(values,[2.5,97.5],axis=0)
    return {'ACC_difference_pp_95CI':ci[:,0].tolist(),'CER_difference_pp_95CI':ci[:,1].tolist(),
        'direction':'first minus second','draws':draws,'unit':'group_id','multiplicity':'exploratory unadjusted intervals; not a confirmatory significance claim'}


def build_manifest():
    from ocr import cpu_protocol
    from ocr.adaptation.search import finalized
    from ocr.adaptation.benchmark import environment
    from ocr.adaptation.common import settings,check_fp32
    from ocr.adaptation.data import verify_dataset
    from ocr.data import read_split,split_signature
    from ocr.config import save_json
    finalized()  # Test evaluation is blocked until all seven selections are frozen.
    from scripts.vnlp_reviewed_benchmark import verify_reviews
    verify_reviews()
    verify_dataset()
    research=read(OUT/'research_complete.json')
    if research['status']!='complete' or research['test_used']:raise ValueError('Research selection is not locked')
    plan=read(OUT/'frozen_plan.json');cfg=settings()
    rows=read_split(ROOT/cfg['dataset'],'test','det');val=read_split(ROOT/cfg['dataset'],'val','det')
    from scripts.vnlp_final_registry import registry as final_registry
    models=final_registry()
    seed_models={}  # Historical seed/architecture studies remain archived; main table has seven entries.
    for spec in [*models.values(),*seed_models.values()]:
        f=Path(spec['directory'])/'onnx'
        spec['files']={p.name:digest(p) for p in sorted(f.iterdir()) if p.is_file()}
        for p in f.glob('*.onnx'):check_fp32(p)
        spec['onnx_bytes']=sum(p.stat().st_size for p in f.glob('*.onnx'))
    orders=[]
    for i in range(5):
        names=list(models);random.Random(42+i).shuffle(names);orders.append(names)
    manifest={'schema':1,'scope':'cropped whole plate to final text, including preprocessing and postprocessing; excludes I/O and initialization',
        'inference_review_amendment':read(inference_amendment_path()),
        'selection_locked_before_current_benchmark':True,'test_used_for_selection':False,
        'prior_test_exposure':read(OUT/'benchmark_pre_audit_stop/test_exposure.json'),
        'models':models,'seed_models':seed_models,'orders':orders,
        'environment':environment(),'cpu_protocol':cpu_protocol.apply(),'power':quiet_power(),
        'parameters':cfg['benchmark'],'seed':42,'test_signature':split_signature(rows),'val_signature':split_signature(val),
        'research_plan_sha256':digest(OUT/'frozen_plan.json'),'research_selection_sha256':digest(OUT/'research_complete.json'),
        'benchmark_code_sha256':digest(__file__),'runtime_code_sha256':digest(ROOT/'scripts/vietlpr_research_runtime.py'),
        'dataset':cfg['dataset'],'dataset_fingerprint':cfg['dataset_fingerprint'],'created':time.time()}
    if manifest['power']['ac'] is False:raise ValueError('AC power required')
    save_json(BENCH/'manifest.json',manifest)
    return manifest


def validate_manifest(m):
    from ocr.adaptation.benchmark import environment
    if m['benchmark_code_sha256']!=digest(__file__) or m['runtime_code_sha256']!=digest(ROOT/'scripts/vietlpr_research_runtime.py'):raise ValueError('Benchmark code changed')
    if m['research_plan_sha256']!=digest(OUT/'frozen_plan.json') or m['research_selection_sha256']!=digest(OUT/'research_complete.json'):raise ValueError('Research selection changed')
    if m['environment']!=environment() or m['power']!=quiet_power():raise ValueError('Hardware/power changed')
    amendment=inference_amendment_path()
    if m['inference_review_amendment']!=read(amendment):raise ValueError('Inference review amendment changed')
    for path,sha in m['inference_review_amendment']['code_sha256'].items():
        if digest(ROOT/path)!=sha:raise ValueError('Inference review source changed')
    for spec in [*m['models'].values(),*m['seed_models'].values()]:
        for name,sha in spec['files'].items():
            if digest(Path(spec['directory'])/'onnx'/name)!=sha:raise ValueError('Model artifact changed')


def worker(name,round_index,seed_only=False):
    import cv2
    import psutil
    from ocr import cpu_protocol
    from ocr.config import save_json
    from ocr.data import read_split,image,split_signature
    from ocr.metrics import normalize
    from ocr.adaptation.runtime import pipeline_from_directory
    from ocr.adaptation.measurement import measure_pass
    from scripts.vietlpr_research_runtime import GeometryLPR
    m=read(BENCH/'manifest.json');validate_manifest(m);cpu_protocol.apply(m['cpu_protocol']);cv2.setNumThreads(1)
    spec=m['seed_models' if seed_only else 'models'][name];folder=Path(spec['directory'])/'onnx'
    if spec['adapter']=='geometry':
        lpr=GeometryLPR(str(folder/'det.onnx'),str(folder/'rec.onnx'),str(folder/'lpr_config.json'),threads=4)
        def infer(im):return {'text':normalize(lpr(im)['plate'])}
    else:infer=pipeline_from_directory(spec['directory'],4)
    dataset=ROOT/m['dataset'];rows=read_split(dataset,'test','det');val=read_split(dataset,'val','det')
    if split_signature(rows)!=m['test_signature'] or split_signature(val)!=m['val_signature']:raise ValueError('Dataset changed')
    pixels=[image(r['path']) for r in rows];warm=image(val[0]['path'])
    predictions,times,before=measure_pass(infer,pixels,warm,m['parameters'],42+round_index,
        lambda:{'power':quiet_power(),'cpu_percent':psutil.cpu_percent(1),'time':time.time()})
    if quiet_power()!=m['power']:raise ValueError('Power changed during pass')
    cpu_protocol.check(m['cpu_protocol'])
    path=BENCH/'seed_accuracy'/f'{name}.json' if seed_only else BENCH/'passes'/name/f'round_{round_index+1}.json'
    save_json(path,{'model':name,'round':round_index,
        'manifest_sha256':digest(BENCH/'manifest.json'),'before':before,
        'details':[{'image':r['relative'],'GT':r['text'],'prediction':p,'time_ms':t} for r,p,t in zip(rows,predictions,times)]})


def collect():
    import numpy as np
    from ocr.config import save_json
    from ocr.metrics import text_scores
    from ocr.adaptation.benchmark import render
    m=read(BENCH/'manifest.json');validate_manifest(m)
    group_map={}
    for line in (ROOT/m['dataset']/'samples.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if row['split']=='test':group_map[row['det_image']]=row['group_id']
    results=[];all_records={}
    for name,spec in m['models'].items():
        passes=[read(BENCH/'passes'/name/f'round_{i+1}.json') for i in range(5)]
        for i,r in enumerate(passes):
            if r['manifest_sha256']!=digest(BENCH/'manifest.json') or r['model']!=name or r['round']!=i:raise ValueError('Pass provenance mismatch')
            if [(d['image'],d['GT'],d['prediction']) for d in r['details']]!=[(d['image'],d['GT'],d['prediction']) for d in passes[0]['details']]:raise ValueError('Unstable predictions')
            if any(not math.isfinite(d['time_ms']) or d['time_ms']<=0 for d in r['details']):raise ValueError('Invalid timing')
        records=passes[0]['details'];all_records[name]=records;groups=[group_map[r['image']] for r in records]
        means=[statistics.mean(d['time_ms'] for d in r['details']) for r in passes]
        results.append({'Model':name,**text_scores([r['prediction'] for r in records],[r['GT'] for r in records]),
            'Speed':statistics.mean(means),'Speed_std':statistics.stdev(means),'FPS':1000/statistics.mean(means),
            'round_mean_ms':means,'p50_ms':float(np.median([d['time_ms'] for r in passes for d in r['details']])),
            'p95_ms':float(np.percentile([d['time_ms'] for r in passes for d in r['details']],95)),
            'onnx_bytes':spec['onnx_bytes'],**clustered_interval(records,groups)})
    groups=[group_map[r['image']] for r in next(iter(all_records.values()))]
    pairs={}
    for other in [name for name in all_records if name!='VietLPR_v1']:
        pairs[f'VietLPR_v1 minus {other}']=paired_interval(all_records['VietLPR_v1'],all_records[other],groups)
    research=read(OUT/'research_complete.json');seed_summary={}
    for recipe in set(r['recipe'] for r in research['results']):
        records=[r for r in research['results'] if r['recipe']==recipe]
        confirm=[r for r in records if r['seed']!=42]
        seed_summary[recipe]={'all_seed_results':[{k:r[k] for k in ('seed','scores')} for r in records],
            'validation_all_seeds_mean_sd':{metric:{'mean':statistics.mean(r['scores'][metric] for r in records),
                'sd':statistics.stdev(r['scores'][metric] for r in records) if len(records)>1 else None} for metric in ('ACC','CER')},
            'confirmatory_seed_count':len(confirm),'pilot_seed_excluded_confirmatory_mean':{metric:statistics.mean(r['scores'][metric] for r in confirm) for metric in ('ACC','CER')} if confirm else None}
    test_seeds={}
    for name,spec in m['seed_models'].items():
        record=read(BENCH/'seed_accuracy'/f'{name}.json')
        if record['manifest_sha256']!=digest(BENCH/'manifest.json'):raise ValueError('Seed evaluation provenance mismatch')
        score=text_scores([r['prediction'] for r in record['details']],[r['GT'] for r in record['details']])
        test_seeds.setdefault(spec['recipe'],[]).append({'seed':spec['seed'],'scores':score})
    test_summary={recipe:{'results':records,'mean_sd':{metric:{'mean':statistics.mean(r['scores'][metric] for r in records),
        'sd':statistics.stdev(r['scores'][metric] for r in records) if len(records)>1 else None} for metric in ('ACC','CER')},
        'confirmatory_seeds':[r for r in records if r['seed']!=42]} for recipe,records in test_seeds.items()}
    save_json(BENCH/'results.json',results);save_json(BENCH/'paired_intervals.json',pairs);save_json(BENCH/'validation_seed_stability.json',seed_summary)
    save_json(BENCH/'test_seed_stability.json',test_summary)
    originals=[r for r in results if m['models'][r['Model']]['kind']=='original_seven']
    note='\n\nExactly seven model entries are compared. VietLPR_v1 uses the best completed original-architecture validation candidate; its older pinned pair, geometry-only control and FPN64 variant remain historical research artifacts outside this table. Tiny and LPRNet receive an additional bounded validation-only inference review of retained checkpoints before this benchmark. All preprocessing and decoding costs are timed. Training and tuning budgets differ between models and do not establish global optima. Earlier test passes were started before this additional review and are archived as exploratory; selection uses validation only, but this is repeated test evaluation, not a strict single-use untouched holdout. See the versioned inference amendment for each search budget.\n'
    (BENCH/'seven_models.md').write_text(render(originals)+note,encoding='utf-8')
    (BENCH/'research_comparison.md').write_text(render(results)+note+'\nFP32 CPU i5-14600K; the three historical VietLPR controls are not benchmarked again.\n',encoding='utf-8')
    save_json(BENCH/'state.json',{'status':'complete','passes':len(results)*5,'test_not_used_for_selection':True})


def run():
    from ocr.paddle_suite_state import model_lock
    from ocr.config import save_json
    BENCH.mkdir(parents=True,exist_ok=True)
    with model_lock(ROOT/'runs/ocr_vnlp/automation'),model_lock(BENCH):
        m=read(BENCH/'manifest.json') if (BENCH/'manifest.json').is_file() else build_manifest()
        validate_manifest(m)
        for i,names in enumerate(m['orders']):
            for name in names:
                path=BENCH/'passes'/name/f'round_{i+1}.json'
                if not path.exists():
                    save_json(BENCH/'state.json',{'status':'running','model':name,'round':i+1})
                    subprocess.run([sys.executable,str(Path(__file__)),'worker','--model',name,'--round',str(i)],cwd=ROOT,
                        check=True,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        for name in m['seed_models']:
            if not (BENCH/'seed_accuracy'/f'{name}.json').exists():
                subprocess.run([sys.executable,str(Path(__file__)),'worker','--model',name,'--round','0','--seed-only'],cwd=ROOT,
                    check=True,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        collect()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','worker','collect']);p.add_argument('--model');p.add_argument('--round',type=int);p.add_argument('--seed-only',action='store_true')
    a=p.parse_args()
    if a.action=='worker':worker(a.model,a.round,a.seed_only)
    elif a.action=='collect':collect()
    else:run()
