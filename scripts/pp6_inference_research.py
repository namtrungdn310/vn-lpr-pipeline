"""Resumable, bounded, validation-only PP6 inference research on retained weights."""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
NAME='PP-OCRv6_small';STUDY=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/NAME
OUT=ROOT/'runs/ocr_vnlp/research/pp6_inference'
from scripts.pp6_research_runtime import POLICY,digest,source_hashes


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def code_identity():
    return {'policy_sha256':digest(POLICY),'runtime_source_hashes':source_hashes(),
        'research_code_sha256':digest(__file__),'export_code_sha256':digest(ROOT/'scripts/export_pp6_checkpoint_variant.py')}


def root_for_study():
    from ocr.config import save_json
    OUT.mkdir(parents=True,exist_ok=True);pointer=OUT/'active.json';code=code_identity()
    if pointer.exists():
        old=read(pointer)
        if old['code_identity']==code:return Path(old['run_dir'])
    baseline=read(STUDY/'component_result.json');frozen=Path(baseline['folder'])/'frozen.json'
    key=signature({'code_identity':code,'baseline_frozen_sha256':digest(frozen)})[:16]
    run=OUT/key;run.mkdir(parents=True,exist_ok=True)
    if not (run/'baseline_result.json').exists():save_json(run/'baseline_result.json',baseline)
    save_json(pointer,{'code_identity':code,'run_dir':str(run),'baseline_frozen_sha256':digest(frozen)})
    return run


def status(run,phase,done=0,total=0,**extra):
    from ocr.config import save_json
    result={'status':'running','model':NAME,'pid':os.getpid(),'phase':phase,'completed':done,'total':total,
        'progress_percent':round(100*done/total,2) if total else 0.,'updated':time.time(),**extra}
    save_json(run/'state.json',result)
    output=ROOT/'runs/ocr_vnlp/audits/model_results'/NAME;output.mkdir(parents=True,exist_ok=True)
    temporary=output/'research_result.pending.txt';temporary.write_text(
        f"PP-OCRv6_small additional inference research\nStatus: {result['status']}\nPhase: {phase}\nProgress: {result['progress_percent']:.2f}% ({done}/{total})\n"
        f"Study: {run}\nNo additional GPU training. Validation only. The current selected model is preserved until a full-validation improvement passes.\n",encoding='utf-8')
    temporary.replace(output/'research_result.txt')


def set_resources(production=False):
    import psutil
    from ocr.cpu_protocol import topology
    cores=topology();highest=max(c['efficiency'] for c in cores)
    physical=sorted(c['logical'][0] for c in cores if c['efficiency']==highest)
    efficient=sorted(i for c in cores if c['efficiency']<highest for i in c['logical'])
    selected=physical[-4:] if production else (efficient or physical[-2:])
    process=psutil.Process();process.cpu_affinity(selected)
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    return {'affinity':selected,'priority':'below_normal','production_validation':production}


class MemoryPause(Exception):pass


def memory_check():
    from scripts.training_memory_preflight import memory_snapshot
    m=memory_snapshot()
    if m['available_gib']<4.75 or m['commit_used_gib']/m['commit_limit_gib']>=.88:raise MemoryPause()


def wait_memory(run,required=6):
    from scripts.training_memory_preflight import memory_snapshot
    while True:
        m=memory_snapshot()
        if m['available_gib']>=required and m['commit_used_gib']/m['commit_limit_gib']<.85:return
        status(run,'waiting_memory',memory=m);time.sleep(30)


def research_session(path):
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    opts.enable_cpu_mem_arena=False;opts.enable_mem_pattern=False;opts.log_severity_level=3
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])


def registry(run,baseline):
    from ocr.config import save_json
    from ocr.adaptation.search import profile
    from ocr.adaptation.common import validate_frozen
    value=read(STUDY/'component_request.json');models={}
    for record in value['candidates']:
        folder=Path(record['folder']);key=folder.parents[1].name
        with profile(record['profile']):frozen=validate_frozen(NAME)
        models[key]={'folder':str(folder),'profile':record['profile'],'source_kind':key,
            'det_sha256':digest(folder/'onnx/det.onnx'),'rec_sha256':digest(folder/'onnx/rec.onnx'),
            'training_config':frozen['training_config'],'details':frozen['details']}
    folder=Path(baseline['folder'])
    with profile(baseline['profile']):frozen=validate_frozen(NAME)
    models['baseline']={'folder':str(folder),'profile':baseline['profile'],'source_kind':'frozen_baseline',
        'det_sha256':digest(folder/'onnx/det.onnx'),'rec_sha256':digest(folder/'onnx/rec.onnx'),
        'training_config':frozen['training_config'],'details':frozen['details']}
    if read(POLICY)['export_existing_latest_det']:
        for trial in ['initial_1','initial_2']:
            source=Path(models[trial]['folder']);variant_run=STUDY/'extra_inference_reviews'/run.name/'checkpoint_exports'/f'{trial}_latest'/'attempt_0'
            log=run/f'export_{trial}_latest.log';wait_memory(run,required=8)
            command=[str(ROOT/'.venv-paddle-export/Scripts/python.exe'),'-u','-B',str(ROOT/'scripts/vnlp_runtime_module.py'),
                'scripts.export_pp6_checkpoint_variant','--source-profile',models[trial]['profile'],'--source-folder',str(source),'--run-dir',str(variant_run)]
            with log.open('ab') as stream:
                process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1'},
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                try:
                    returncode=process.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    import psutil
                    try:
                        children=psutil.Process(process.pid).children(recursive=True)
                        for child in reversed(children):
                            try:child.terminate()
                            except psutil.NoSuchProcess:pass
                    except psutil.NoSuchProcess:pass
                    process.kill();process.wait()
                    save_json(run/f'export_{trial}_excluded.json',{'status':'excluded','reason':'CPU export exceeded the 15-minute bound. Keep original frozen checkpoints.','log':str(log)})
                    continue
            target=variant_run/NAME
            if returncode or not (target/'frozen.json').exists():
                save_json(run/f'export_{trial}_excluded.json',{'status':'excluded','reason':'Strict CPU export did not pass; keep original parity tolerances.','log':str(log)})
                continue
            exported=read(target/'frozen.json')
            models[f'{trial}_latest']={'folder':str(target),'profile':str(variant_run/'profile.json'),'source_kind':'latest_det_export_only',
                'det_sha256':digest(target/'onnx/det.onnx'),'rec_sha256':digest(target/'onnx/rec.onnx'),
                'training_config':models[trial]['training_config'],'details':exported['details']}
    save_json(run/'checkpoint_registry.json',models);return models


def recipe_id(recipe,models):
    fields={k:v for k,v in recipe.items() if k not in ('det','rec','id','order')}
    return signature({**fields,'det_sha256':models[recipe['det']]['det_sha256'],'rec_sha256':models[recipe['rec']]['rec_sha256']})[:16]


def make_pipeline(recipe,models,det,rec):
    from ocr.paddle_suite_runtime import Preprocessor
    from third_party.PaddleOCR_suite.processors import CropByPolys,SortQuadBoxes
    from scripts.paddle_native_rows_runtime import NativeRowsPipeline,NativeQuadSorter,configure_rec_input
    from scripts.paddle_refined_runtime import CountNativeCrops
    from scripts.pp6_research_runtime import configure_pipeline
    parent=read(Path(models['baseline']['folder'])/'onnx/runtime.json')
    pipeline=object.__new__(NativeRowsPipeline);pipeline.pre=Preprocessor(models[recipe['rec']]['folder'],recipe['resize'])
    pipeline.rule={**parent['native_quad_review']['rule'],'rec_input_mode':recipe['rec_input_mode']}
    configure_rec_input(pipeline.pre,recipe['rec_input_mode']);pipeline.det=det;pipeline.rec=rec
    pipeline.postprocess={**parent['postprocess'],'unclip_ratio':recipe['unclip_ratio']};pipeline.drop_score=parent['drop_score'];pipeline.layout_rescue=True
    pipeline.sort=NativeQuadSorter(SortQuadBoxes(),pipeline);pipeline.cropper=CountNativeCrops(CropByPolys(),pipeline);pipeline.records=[];pipeline.native_crop_count=0
    return configure_pipeline(pipeline,recipe)


def evaluate_once(run,phase,recipes,models,rows,indices,ledger):
    import numpy as np
    from ocr.data import image
    from ocr.config import save_json
    groups={}
    for recipe in recipes:
        key=(models[recipe['det']]['det_sha256'],signature(recipe['resize']));groups.setdefault(key,[]).append(recipe)
    total=len(recipes)*len(indices)
    for group in groups.values():
        if all(str(i) in ledger['predictions'].get(r['id'],{}) for r in group for i in indices):continue
        memory_check();wait_memory(run)
        det=research_session(Path(models[group[0]['det']]['folder'])/'onnx/det.onnx');rec_engines={};pipelines={}
        for recipe in group:
            sha=models[recipe['rec']]['rec_sha256']
            if sha not in rec_engines:rec_engines[sha]=research_session(Path(models[recipe['rec']]['folder'])/'onnx/rec.onnx')
            pipelines[recipe['id']]=make_pipeline(recipe,models,det,rec_engines[sha])
            ledger['predictions'].setdefault(recipe['id'],{})
        current=pipelines[group[0]['id']]
        cache_key=models[group[0]['det']]['det_sha256'][:16]+'_'+hashlib.sha256(json.dumps(group[0]['resize'],sort_keys=True).encode()).hexdigest()[:10]
        cache=STUDY/'inference_cache'/cache_key;cache.mkdir(parents=True,exist_ok=True)
        for n,index in enumerate(indices):
            pending=[r for r in group if str(index) not in ledger['predictions'][r['id']]]
            if not pending:continue
            if n%8==0:memory_check()
            pixels=image(rows[index]['path']);file=cache/f'{index:05d}.npz'
            if file.exists():
                with np.load(file) as saved:raw=([saved['prob']],saved['shapes'])
            else:
                raw=current.detect_raw(pixels);temp=file.with_suffix('.pending.npz');np.savez_compressed(temp,prob=raw[0][0],shapes=raw[1]);temp.replace(file)
            for recipe in pending:ledger['predictions'][recipe['id']][str(index)]=pipelines[recipe['id']].recognize(pixels,raw)['text']
            if n%8==0 or n+1==len(indices):
                save_json(run/f'{phase}_predictions.json',ledger);done=sum(len(v) for v in ledger['predictions'].values());status(run,phase,done,total)
        del current,pipelines,rec_engines,det;gc.collect()


def evaluate(run,phase,recipes,models,rows,indices):
    from ocr.config import save_json
    from ocr.metrics import text_scores
    path=run/f'{phase}_predictions.json';ledger=read(path) if path.exists() else {'predictions':{}}
    for recipe in recipes:ledger['predictions'].setdefault(recipe['id'],{})
    while True:
        paused=False
        try:evaluate_once(run,phase,recipes,models,rows,indices,ledger)
        except MemoryPause:paused=True
        if not paused:break
        save_json(path,ledger);gc.collect();wait_memory(run)
    results=[{'recipe':recipe,'scores':text_scores([ledger['predictions'][recipe['id']][str(i)] for i in indices],[rows[i]['text'] for i in indices])} for recipe in recipes]
    save_json(run/f'{phase}_results.json',results);return sorted(results,key=lambda r:(-r['scores']['correct'],r['scores']['CER'],r['recipe']['order']))


def stage_candidate(run,recipe,models,base_config):
    from ocr.config import save_json
    target_run=STUDY/'extra_inference_reviews'/run.name/'full_candidates'/recipe['id'];folder=target_run/NAME;(folder/'onnx').mkdir(parents=True,exist_ok=True)
    base=Path(models['baseline']['folder']);det=Path(models[recipe['det']]['folder']);rec=Path(models[recipe['rec']]['folder'])
    for file in (base/'onnx').iterdir():
        if file.is_file():shutil.copy2(file,folder/'onnx'/file.name)
    for task,source in [('det',det),('rec',rec)]:
        for name in [f'{task}.onnx',f'{task}.yml']:shutil.copy2(source/'onnx'/name,folder/'onnx'/name)
    for file in (folder/'onnx').glob('export_compat*.json'):file.unlink()
    for file in (det/'onnx').glob('export_compat*.json'):shutil.copy2(file,folder/'onnx'/file.name)
    runtime=read(base/'onnx/runtime.json');runtime['family']='paddle_pp6_research';runtime['resize']=recipe['resize']
    runtime['postprocess']['unclip_ratio']=recipe['unclip_ratio'];runtime['native_quad_review']['rule']['rec_input_mode']=recipe['rec_input_mode']
    runtime['pp6_research']={'recipe':recipe,'policy_sha256':digest(POLICY),'source_hashes':source_hashes()}
    save_json(folder/'onnx/runtime.json',runtime);cfg=copy.deepcopy(base_config);cfg['run_dir']=target_run.relative_to(ROOT).as_posix();cfg['prepared_data_dir']='runs/ocr_vnlp/data'
    cfg['trial_context']={'model':NAME,'trial':'pp6_inference_research','attempt':0,'smoke':False,'spec':{'additional_training_trials':0,'recipe_id':recipe['id']}}
    save_json(target_run/'profile.json',cfg);return folder,target_run/'profile.json'


def full_once(run,recipe,models,base_config,rows,ledger):
    from ocr.config import save_json
    from ocr.data import image
    from scripts.pp6_research_runtime import pipeline_from_directory
    memory_check();folder,profile=stage_candidate(run,recipe,models,base_config);pipeline=pipeline_from_directory(folder,4)
    for index,row in enumerate(rows):
        if str(index) in ledger['rows']:continue
        if index%10==0:memory_check()
        output=pipeline(image(row['path']));ledger['rows'][str(index)]={'prediction':output['text'],'reference':row['text'],'relative':row['relative']}
        if index%10==0 or index+1==len(rows):
            save_json(run/f'full_{recipe["id"]}.json',ledger);status(run,'full_validation',len(ledger['rows']),len(rows),recipe_id=recipe['id'])
    return folder,profile


def full_validation(run,recipe,models,base_config,rows):
    from ocr.config import save_json
    from ocr.data import split_signature
    from ocr.metrics import text_scores
    path=run/f'full_{recipe["id"]}.json';ledger=read(path) if path.exists() else {'rows':{},'val_signature':split_signature(rows)}
    if ledger['val_signature']!=split_signature(rows):raise ValueError('Validation identity changed')
    while True:
        paused=False
        try:folder,profile=full_once(run,recipe,models,base_config,rows,ledger)
        except MemoryPause:paused=True
        if not paused:break
        save_json(path,ledger);gc.collect();wait_memory(run)
    scores=text_scores([ledger['rows'][str(i)]['prediction'] for i in range(len(rows))],[r['text'] for r in rows])
    return {'recipe':recipe,'scores':scores,'folder':str(folder),'profile':str(profile),'fresh_full_validation_verified':True}


def unique_recipes(values,models):
    result=[];seen=set()
    for recipe in values:
        recipe=copy.deepcopy(recipe);recipe.pop('id',None);recipe.pop('order',None);key=recipe_id(recipe,models)
        if key in seen:continue
        seen.add(key);recipe.update(id=key,order=len(result));result.append(recipe)
    return result


def publish(run,baseline,winner,models,report):
    from ocr.config import save_json
    from ocr.adaptation.search import study,promote,profile,convergence
    from ocr.adaptation.common import directory,validate_frozen,freeze
    from ocr.paddle_suite_state import model_lock
    from scripts.study_paddle_native_rows import better
    _,plan,key,_=study();target=directory(NAME);folder=Path(winner['folder']);recipe=winner['recipe']
    details=copy.deepcopy(read(Path(baseline['folder'])/'frozen.json')['details']);quality=copy.deepcopy(baseline['quality_checks']);quality['pp6_inference_research']=report;details['quality_checks']=quality
    result=copy.deepcopy(baseline);result.update(folder=str(folder),profile=winner['profile'],scores=winner['scores'],quality_checks=quality)
    for task in ['det','rec']:
        source=models[recipe[task]]
        details['component_training_configs'][task]=source['details'].get('component_training_configs',{}).get(task,source['training_config'])
        checks=source['details']['conversion_checks'];details['conversion_checks'][task]=checks.get(task,checks) if isinstance(checks,dict) else checks
        details[f'research_{task}_source']=source
        result.setdefault('component_convergence',{})[task]='pretrained_epoch0_selected' if source['source_kind']=='epoch0' else baseline.get('component_convergence',{}).get(task,'not_checked')
    result['component_source_folders']=sorted(set([*baseline.get('component_source_folders',[]),models[recipe['det']]['folder'],models[recipe['rec']]['folder']]))
    save_json(folder/'onnx/pp6_inference_research.json',report)
    with profile(winner['profile']):freeze(NAME,details);validate_frozen(NAME)
    with model_lock(ROOT/'runs/ocr_vnlp/user_selection'):
        journal=run/'publication.json'
        if (target/'frozen.json').exists():
            old=validate_frozen(NAME)
            if old['details'].get('quality_checks',{}).get('pp6_inference_research',{}).get('revision')==report['revision']:return result
            if old['details'].get('study_id')!=key:raise ValueError('Canonical study changed')
            if not better(winner['scores'],old['details']['val_scores']):return None
            archive=ROOT/'runs/ocr_vnlp/selection_history'/NAME/f'{digest(target/"frozen.json")[:16]}_before_pp6_research'
            if archive.exists():raise FileExistsError('Research publication archive exists')
            archive.parent.mkdir(parents=True,exist_ok=True);save_json(journal,{'archive':str(archive),'old_details':old['details']});target.rename(archive)
        else:
            recovery=read(journal);archive=Path(recovery['archive']);old={'details':recovery['old_details']}
            if not archive.exists():raise ValueError('Research recovery archive missing')
            if target.exists():target.rename(run/f'partial_publication_{time.time_ns()}')
        try:promote(NAME,result,key,old['details']['search_plan'],read(STUDY/'trials.json'));validate_frozen(NAME)
        except BaseException:
            if target.exists():target.rename(run/f'failed_publication_{time.time_ns()}')
            archive.rename(target);raise
        save_json(STUDY/'component_result.json',result);completion=read(STUDY/'execution_budget_complete.json');completion['scores']=result['scores'];completion['pp6_inference_research']=str(run/'result.json');save_json(STUDY/'execution_budget_complete.json',completion)
    return result


def run():
    import cv2,random
    from ocr.config import save_json
    from ocr.data import read_split,split_signature
    from ocr.metrics import text_scores
    from ocr.adaptation.search import profile
    from ocr.adaptation.common import validate_frozen
    from ocr.paddle_suite_state import model_lock
    from scripts.study_paddle_native_rows import better
    from scripts.watch_vnlp_model_result import snapshot,render
    policy=read(POLICY)
    if not policy['enabled'] or policy['model']!=NAME or policy['selection_split']!='val' or policy['test_used'] or policy['additional_training_trials']:raise ValueError('Invalid PP6 research scope')
    run_dir=root_for_study();cv2.setNumThreads(1)
    with model_lock(run_dir/'research'):
        if (run_dir/'result.json').exists() and read(run_dir/'result.json')['status']=='complete':return read(run_dir/'result.json')
        try:
            resources=set_resources();baseline=read(run_dir/'baseline_result.json')
            with profile(baseline['profile']):validate_frozen(NAME)
            base_runtime=read(Path(baseline['folder'])/'onnx/runtime.json');base_config=read(ROOT/'configs/ocr/vnlp_training.json')
            rows=read_split(ROOT/base_config['dataset'],'val','det');references=[r['text'] for r in rows]
            earlier=baseline['quality_checks'].get('pp6_inference_research')
            if earlier:
                baseline_rows=read(OUT/earlier['revision']/f'full_{earlier["winner"]["recipe"]["id"]}.json')['rows']
            else:
                native=baseline['quality_checks']['native_quad_review'];baseline_rows=read(STUDY/'native_quad_reviews'/native['revision']/'fresh_validation.json')['rows']
            if text_scores([baseline_rows[str(i)]['prediction'] for i in range(len(rows))],references)!=baseline['scores']:raise ValueError('Frozen baseline record changed')
            save_json(run_dir/'plan.json',{'code_identity':code_identity(),'policy':policy,'baseline_scores':baseline['scores'],'val_signature':split_signature(rows),'resources':resources,'test_used':False})
            status(run_dir,'export_existing_checkpoints');models=registry(run_dir,baseline)
            indices=random.Random(policy['seed']).sample(range(len(rows)),min(policy['confirmation_samples'],len(rows)));pilot=indices[:policy['pilot_samples']]
            previous_recipe=base_runtime.get('pp6_research',{}).get('recipe',{})
            base={'det':'baseline','rec':'baseline','resize':base_runtime['resize'],'unclip_ratio':base_runtime['postprocess']['unclip_ratio'],
                'crop_geometry':previous_recipe.get('crop_geometry','minarea'),'rec_input_mode':base_runtime['native_quad_review']['rule']['rec_input_mode'],
                'decoder':previous_recipe.get('decoder','greedy'),'beam_width':policy['beam_width'],'beam_top_symbols':policy['beam_top_symbols']}
            phase_a=[base]
            for resize in policy['resize_candidates']:
                for geometry in policy['crop_geometries']:
                    for unclip in policy['unclip_ratios']:
                        phase_a.append({**base,'resize':base_runtime['resize'] if resize=='native_eval' else {'resize_long':resize},'crop_geometry':geometry,'unclip_ratio':unclip})
            phase_a=unique_recipes(phase_a,models);a=evaluate(run_dir,'geometry_pilot',phase_a,models,rows,pilot)
            best=a[0]['recipe'];phase_b=[base,best]
            dets=list(models);recs=[k for k in models if not k.endswith('_latest')]
            for det in dets:
                for rec in recs:
                    for mode in policy['rec_input_modes']:phase_b.append({**best,'det':det,'rec':rec,'rec_input_mode':mode})
            phase_b=unique_recipes(phase_b,models);b=evaluate(run_dir,'checkpoint_pilot',phase_b,models,rows,pilot)
            phase_c=[base,*[r['recipe'] for r in a[:2]],*[r['recipe'] for r in b[:2]]]
            for candidate in b[:2]:
                for decoder in policy['decoder_modes']:phase_c.append({**candidate['recipe'],'decoder':decoder})
            phase_c=unique_recipes(phase_c,models);c=evaluate(run_dir,'decoder_pilot',phase_c,models,rows,pilot)
            confirm=unique_recipes([base,*[r['recipe'] for r in c[:policy['confirmation_candidates']]]],models)
            confirmed=evaluate(run_dir,'confirmation',confirm,models,rows,indices)
            finalists=[r['recipe'] for r in confirmed if r['recipe']['id']!=recipe_id({k:v for k,v in base.items() if k not in ('id','order')},models)][:policy['full_validation_candidates']]
            gc.collect();resources=set_resources(production=True);full=[]
            for candidate in finalists:wait_memory(run_dir);full.append(full_validation(run_dir,candidate,models,base_config,rows));gc.collect()
            eligible=[r for r in full if better(r['scores'],baseline['scores'])]
            winner=None
            if eligible:
                maximum=max(r['scores']['correct'] for r in eligible);winner=min([r for r in eligible if r['scores']['correct']>=maximum-1],key=lambda r:(r['scores']['CER'],-r['scores']['ACC'],r['recipe']['order']))
            report={'status':'complete','revision':run_dir.name,'selection_split':'val','test_used':False,'additional_training_trials':0,'code_identity':code_identity(),
                'baseline_scores':baseline['scores'],'selected_scores':winner['scores'] if winner else baseline['scores'],'improves_baseline':bool(winner),'policy':policy,
                'geometry_candidates':len(phase_a),'checkpoint_candidates':len(phase_b),'decoder_candidates':len(phase_c),'confirmation_candidates':len(confirm),
                'fresh_full_validation_candidates':len(full),'full_results':full,'winner':winner,'val_signature':split_signature(rows),'production_validation_resources':resources,
                'timing_benchmark_performed':False,'claim':'Best among the evaluated retained recipes; not a global optimum. Extra PP6 inference tuning budget is disclosed.'}
            selected=publish(run_dir,baseline,winner,models,report) if winner else None
            if winner and selected is None:report.update(improves_baseline=False,selected_scores=read(ROOT/'runs/ocr_vnlp'/NAME/'selection.json')['val_scores'],publication_decision='Retain a newer or better live canonical model')
            if selected:
                save_json(run_dir/'selected_result.json',selected)
                report['selected_artifact']={k:selected[k] for k in ['folder','profile','scores']};state=snapshot(NAME);save_json(ROOT/'runs/ocr_vnlp/audits/model_results'/NAME/'status.json',state)
                (ROOT/'runs/ocr_vnlp/audits/model_results'/NAME/'result.txt').write_text(render(state),encoding='utf-8')
            save_json(run_dir/'result.json',report);status(run_dir,'complete',1,1,selected_scores=report['selected_scores'],improves_baseline=report['improves_baseline'])
            save_json(run_dir/'state.json',{**read(run_dir/'state.json'),'status':'complete'})
            summary=f"PP-OCRv6_small extra inference research complete.\nBaseline: {baseline['scores']}\nSelected: {report['selected_scores']}\nImproved: {report['improves_baseline']}\nFull report: {run_dir/'result.json'}\nNo additional GPU training; validation only.\n"
            (ROOT/'runs/ocr_vnlp/audits/model_results'/NAME/'research_result.txt').write_text(summary,encoding='utf-8');print('PP6_EXTRA_RESEARCH_COMPLETE',json.dumps(report['selected_scores']),flush=True);return report
        except BaseException as error:
            save_json(run_dir/'failure.json',{'error':repr(error),'time':time.time()});status(run_dir,'needs_attention',error=repr(error));raise


def start():
    import psutil
    from ocr.config import save_json
    from ocr.paddle_suite_state import model_lock
    run_dir=root_for_study()
    with model_lock(run_dir/'launch'):
        result=run_dir/'result.json'
        if result.exists() and read(result)['status']=='complete':return {'status':'complete','run_dir':str(run_dir)}
        pointer=run_dir/'process.json'
        if pointer.exists():
            old=read(pointer)
            try:
                p=psutil.Process(old['pid'])
                if abs(p.create_time()-old['create_time'])<.01 and 'pp6_inference_research.py' in ' '.join(p.cmdline()):return old
            except psutil.NoSuchProcess:pass
        with (run_dir/'research.log').open('ab') as log:
            process=subprocess.Popen([str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-u','-B',str(Path(__file__)),'run'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env={**os.environ,'PYTHONIOENCODING':'utf-8'},creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS if os.name=='nt' else 0)
        record={'pid':process.pid,'create_time':psutil.Process(process.pid).create_time(),'run_dir':str(run_dir)};save_json(pointer,record);return record


def ensure_complete():
    import psutil
    result=start();run_dir=Path(result['run_dir'])
    while not (run_dir/'result.json').exists():
        pointer=read(run_dir/'process.json')
        if not psutil.pid_exists(pointer['pid']):raise RuntimeError('PP6 inference research stopped; inspect '+str(run_dir/'failure.json'))
        time.sleep(5)
    return read(run_dir/'result.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','start']);args=parser.parse_args()
    if args.action=='run':run()
    else:print(json.dumps(start()))
