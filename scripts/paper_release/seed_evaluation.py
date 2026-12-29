"""Disclose all five existing schedule seeds; never select a seed on test."""
import gc
from pathlib import Path
import statistics

from .common import ROOT,config,read,save,sha,pipeline,cpu,state,memory


def run(folder):
    from ocr.data import read_split,image,split_signature
    from ocr.metrics import text_scores
    cfg=config();cpu();source=ROOT/'runs/ocr_vnlp/research/paper_vietlpr/research_complete.json';research=read(source)
    seeds=sorted([r for r in research['results'] if r['recipe']=='v1_schedule' and r['status']=='complete' and r['category']=='original_architecture'],key=lambda r:r['seed'])
    if [r['seed'] for r in seeds]!=[42,43,44,45,46]:raise ValueError('Existing five-seed schedule evidence is incomplete')
    identities=[]
    for item in seeds:
        directory=Path(item['run_dir']);complete=read(directory/'complete.json')
        for task in ['det','rec']:
            if complete['onnx_sha256'][task]!=sha(directory/'onnx'/f'{task}.onnx'):raise ValueError('Existing seed graph changed')
        identities.append({'seed':item['seed'],'directory':str(directory),'onnx_sha256':complete['onnx_sha256'],'validation_scores':item['scores']})
    manifest={'research_selection_sha256':sha(source),'selected_registry_sha256':sha(folder/'selected_registry.json'),
        'seeds':identities,'selection_rule':'Evaluate every existing v1_schedule seed, including the pilot. Seed choice in the main table remains frozen on validation; no test reselection.',
        'pilot_seed':42,'confirmation_seeds':[43,44,45,46],'new_training':False}
    path=folder/'seed_evaluation/manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Seed evaluation identities changed')
    save(path,manifest)
    rows=read_split(ROOT/cfg['dataset'],'test','det')
    if split_signature(rows)!=read(folder/'B0/manifest.json')['test_signature']:raise ValueError('Seed test identity changed')
    results=[]
    for number,item in enumerate(identities,1):
        path=folder/'seed_evaluation'/f"seed_{item['seed']}.json"
        if path.exists():results.append(read(path));continue
        state(folder,'existing_seed_evaluation',number-1,len(identities),model='VietLPR_v1',seed=item['seed']);memory(folder)
        infer=pipeline({'directory':item['directory'],'adapter':'geometry'},4);predictions=[infer(image(r['path']))['text'] for r in rows]
        value={**item,'scores':text_scores(predictions,[r['text'] for r in rows]),'split':'repeated_current_test',
            'predictions':[{'image':r['relative'],'GT':r['text'],'prediction':p} for r,p in zip(rows,predictions)]}
        save(path,value);results.append(value);del infer;gc.collect()
    def aggregate(values):
        return {m:{'mean':statistics.mean(v['scores'][m] for v in values),'sd':statistics.stdev(v['scores'][m] for v in values),'n':len(values)} for m in ['ACC','CER']}
    report={'results':results,'all_five_seed_summary':aggregate(results),'four_confirmation_seed_summary':aggregate([v for v in results if v['seed']!=42]),
        'scope':'Same schedule/architecture across independently trained seeds, including a pilot used for recipe choice. Test summaries are descriptive and cannot establish global optimality.',
        'main_table_seed_chosen_on':'val','test_reselection':False,'timing_passes_are_not_training_seeds':True}
    save(folder/'test_seed_stability.json',report);return report
