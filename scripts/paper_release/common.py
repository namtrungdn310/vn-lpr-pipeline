import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
POLICY=ROOT/'configs/ocr/paper_release.json'
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_suffix(path.suffix+'.pending')
    pending.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');pending.replace(path)


def config():return read(POLICY)


def root():
    cfg=config();base=ROOT/cfg['base_benchmark'];key=hashlib.sha256((sha(base/'manifest.json')+sha(POLICY)+json.dumps(sources(),sort_keys=True)).encode()).hexdigest()[:16]
    folder=ROOT/cfg['output_root']/key;folder.mkdir(parents=True,exist_ok=True)
    save(ROOT/cfg['output_root']/'active.json',{'run_dir':str(folder),'policy_sha256':sha(POLICY),'base_manifest_sha256':sha(base/'manifest.json')})
    return folder


def sources():return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def state(folder,phase,done=0,total=0,**extra):
    value={'status':'running','phase':phase,'completed':done,'total':total,'progress_percent':round(100*done/total,2) if total else 0.,'pid':os.getpid(),'updated':time.time(),**extra}
    save(folder/'state.json',value)
    (folder/'progress.txt').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def memory(folder,required=6):
    from scripts.training_memory_preflight import memory_snapshot
    while True:
        value=memory_snapshot()
        if value['available_gib']>=required and value['commit_used_gib']/value['commit_limit_gib']<.85:return
        state(folder,'waiting_memory',memory=value);time.sleep(15)


def child(command,log,timeout=None,env=None):
    """Bounded hidden child with whole-tree cleanup, including Windows venv launcher."""
    import subprocess,psutil
    with Path(log).open('ab') as stream:
        proc=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
            env={**os.environ,**(env or {})},creationflags=subprocess.CREATE_NO_WINDOW)
        try:return proc.wait(timeout=timeout)
        except BaseException:
            try:
                children=psutil.Process(proc.pid).children(recursive=True)
                for item in reversed(children):
                    try:item.terminate()
                    except psutil.NoSuchProcess:pass
            except psutil.NoSuchProcess:pass
            if proc.poll() is None:proc.kill()
            proc.wait();raise


def cpu():
    import cv2,psutil
    from ocr import cpu_protocol
    result=cpu_protocol.apply();cv2.setNumThreads(1)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    return result


def snapshot(folder):
    cfg=config();base=ROOT/cfg['base_benchmark'];dest=folder/'B0'
    if not (dest/'manifest.json').exists():shutil.copytree(base,dest,dirs_exist_ok=True)
    if sha(dest/'manifest.json')!=sha(base/'manifest.json'):raise ValueError('B0 changed during scientific audit')
    manifest=read(dest/'manifest.json')
    for spec in manifest['models'].values():
        for name,value in spec['files'].items():
            if sha(Path(spec['directory'])/'onnx'/name)!=value:raise ValueError('Frozen B0 model changed: '+name)
    execution_path=folder/'execution_manifest.json'
    if execution_path.exists():
        frozen=read(execution_path)
        if frozen['policy_sha256']!=sha(POLICY) or frozen['sources']!=sources() or frozen['base_manifest_sha256']!=sha(dest/'manifest.json'):
            raise ValueError('Resumed execution no longer matches its immutable snapshot')
        return manifest
    archive=folder/'source_snapshot';archive.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,archive/p.name)
    shutil.copy2(POLICY,archive/'paper_release.json')
    save(execution_path,{'policy':cfg,'policy_sha256':sha(POLICY),'sources':sources(),'base_manifest_sha256':sha(dest/'manifest.json'),
        'notebooks':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'notebooks').glob('*.ipynb')) if p.name.startswith(('09_','10_','11_','12_'))},
        'test_metrics_may_not_select_candidates':True,'supplementary_dataset_prior_development_use':True,'original_studies_unchanged':True,'created':time.time()})
    return manifest


def registry(folder):return read(folder/'selected_registry.json') if (folder/'selected_registry.json').exists() else read(folder/'B0/manifest.json')['models']


def pipeline(spec,threads=4):
    from scripts.vnlp_tail_runtime import install
    install()
    from scripts.vietlpr_research_runtime import GeometryLPR
    from ocr.metrics import normalize
    if spec.get('adapter')=='geometry':
        path=Path(spec['directory'])/'onnx';model=GeometryLPR(str(path/'det.onnx'),str(path/'rec.onnx'),str(path/'lpr_config.json'),threads=threads)
        def infer(pixels):return {'text':normalize(model(pixels)['plate'])}
        infer.native=model
    else:
        from ocr.adaptation.runtime import pipeline_from_directory
        infer=pipeline_from_directory(spec['directory'],threads)
    recipe=spec.get('release_recipe',{})
    if 'cct_preprocessing' in recipe:
        import cv2,numpy as np
        from ocr.public_vn_runtime import session
        directory=Path(spec['directory']);runtime=read(directory/'onnx/runtime.json')
        if runtime['family']!='cct':raise ValueError('CCT preprocessing recipe applied to a different family')
        mode=recipe['cct_preprocessing'];engine=session(directory/'onnx/model.onnx',threads)
        def cct_fast(pixels):
            if mode=='raw_resize':
                rgb=cv2.cvtColor(cv2.resize(pixels,(128,64)),cv2.COLOR_BGR2RGB)
            elif mode=='clahe_only':
                h,w=pixels.shape[:2]
                if h<20 or w<60:
                    scale=max(20/h,60/w);pixels=cv2.resize(pixels,(max(60,round(w*scale)),max(20,round(h*scale))),interpolation=cv2.INTER_CUBIC)
                h,w=pixels.shape[:2]
                if h<50 or w<100:
                    scale=max(64/h,200/w);pixels=cv2.resize(pixels,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_CUBIC)
                gray=cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY);gray=cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(gray)
                rgb=cv2.cvtColor(cv2.resize(gray,(128,64)),cv2.COLOR_GRAY2RGB)
            elif mode=='resize_first_native':
                from ocr.adaptation.preprocessing import cct_input
                rgb=cct_input(cv2.resize(pixels,(256,128)))[0]
            else:raise ValueError('Unknown CCT inference preprocessing recipe')
            output=engine.run(None,{engine.get_inputs()[0].name:rgb[None].astype(np.float32)})[0]
            if not np.isfinite(output).all():raise ValueError('Nonfinite CCT output')
            text=''.join(runtime['chars'][int(i)] for i in output.reshape(9,len(runtime['chars'])).argmax(-1)).rstrip('_')
            return {'text':normalize(text)}
        return cct_fast
    if 'recognizer' in recipe:
        from ocr.paddle_suite_runtime import Preprocessor,session
        from scripts.paddle_native_rows_runtime import configure_rec_input
        target=infer.inner if hasattr(infer,'inner') else infer
        pre=Preprocessor(recipe['recognizer']['folder'],{})
        pre.det_resize=target.pre.det_resize
        configure_rec_input(pre,getattr(target,'rule',{}).get('rec_input_mode','dynamic'))
        target.pre=pre;target.rec=session(Path(recipe['recognizer']['folder'])/'onnx/rec.onnx',threads)
    if 'resize_long' in recipe:
        from third_party.PaddleOCR_suite.processors import DetResizeForTest
        target=infer.inner if hasattr(infer,'inner') else infer
        target.pre.det_resize=DetResizeForTest(resize_long=recipe['resize_long'])
    if 'det_max_side_limit' in recipe:
        target=infer.inner if hasattr(infer,'inner') else infer
        if target.pre.det_resize.resize_type!=0:raise ValueError('Native max-side cap requires native resize type 0')
        target.pre.det_resize.max_side_limit=int(recipe['det_max_side_limit'])
    return infer
