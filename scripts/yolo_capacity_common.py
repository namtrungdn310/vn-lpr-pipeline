import os
from pathlib import Path
from scripts.roboflow_paper.common import ROOT, read, save, sha, memory

POLICY=ROOT/'configs/detection/yolo_capacity_research.json'

def config():return read(POLICY)
def folder():
    p=Path(config()['output']);p.mkdir(parents=True,exist_ok=True);return p
def baseline():return Path(config()['baseline'])
def state(phase,done=0,total=0,**extra):
    import time
    save(folder()/'state.json',{'status':'running','phase':phase,'completed':done,'total':total,
        'progress_percent':round(100*done/total,2) if total else 0.,'pid':os.getpid(),'updated':time.time(),**extra})
def validate():
    from scripts.roboflow_paper.common import validate as base_validate
    base_validate();p=folder();manifest=read(p/'plan.json')
    for name,h in manifest['sources'].items():
        if sha(ROOT/name)!=h:raise ValueError('Research source changed: '+name)
    if sha(baseline()/'dataset.json')!=manifest['dataset_sha256']:raise ValueError('Dataset changed')
    if sha(manifest['initial_checkpoint'])!=manifest['initial_checkpoint_sha256']:raise ValueError('Initial model changed')
    return manifest
