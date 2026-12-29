"""Carry native Paddle checkpoints between resource retries without a cold start."""

import copy
import math
from pathlib import Path
import pickle
import shutil

from ocr.config import save_json
from .common import read_json,digest


def checkpoint_epoch(folder):
    folder=Path(folder)
    if not all((folder/f"latest.{ext}").is_file() for ext in ("pdparams","pdopt","states")):
        return 0
    return int(pickle.loads((folder/"latest.states").read_bytes())["epoch"])


def carry_checkpoint(source,target,old_batch,new_batch,samples):
    """Preserve weights/moments, rebase only scheduler coordinates if batch changes."""
    source,target=Path(source),Path(target)
    epoch=checkpoint_epoch(source)
    if not epoch or checkpoint_epoch(target)>=epoch:return None
    if (target/"latest.pdparams").exists():
        raise ValueError("Refuse to overwrite a different existing training attempt")
    target.mkdir(parents=True,exist_ok=True)
    old_steps,new_steps=math.ceil(samples/old_batch),math.ceil(samples/new_batch)
    report={"source":str(source),"target":str(target),"epoch":epoch,"next_epoch":epoch+1,
            "old_batch":old_batch,"new_batch":new_batch,"old_loader_steps":old_steps,
            "new_loader_steps":new_steps,"optimizer_moments_unchanged":True,"files":{}}
    for prefix in ("latest","best_accuracy"):
        for ext in ("pdparams","pdopt","states","pdema","rng"):
            src=source/f"{prefix}.{ext}"
            if not src.is_file():continue
            dst=target/src.name
            if ext=="pdopt" and old_steps!=new_steps:
                optimizer=pickle.loads(src.read_bytes())
                before=copy.deepcopy(optimizer["LR_Scheduler"])
                def scale(state):
                    for key,value in state.items():
                        if key=="last_epoch":state[key]=round(value*new_steps/old_steps)
                        elif isinstance(value,dict):scale(value)
                scale(optimizer["LR_Scheduler"])
                dst.write_bytes(pickle.dumps(optimizer,protocol=4))
                after=pickle.loads(dst.read_bytes())
                if after["LR_Scheduler"]["last_lr"]!=before["last_lr"]:
                    raise ValueError("Checkpoint carry changed the current LR")
                import numpy as np
                for key,value in optimizer.items():
                    if isinstance(value,np.ndarray):np.testing.assert_array_equal(after[key],value)
                report.setdefault("scheduler",{})[prefix]={"before":before,"after":after["LR_Scheduler"]}
            elif ext=="states" and old_steps!=new_steps:
                state=pickle.loads(src.read_bytes())
                # Match the native Windows loop, which executes len(loader)-1 steps.
                state["global_step"]=state["epoch"]*max(1,new_steps-1)
                dst.write_bytes(pickle.dumps(state,protocol=2))
            else:
                shutil.copy2(src,dst)
                if digest(src)!=digest(dst):raise ValueError("Checkpoint copy changed bytes")
            report["files"][dst.name]={"source_sha256":digest(src),"target_sha256":digest(dst)}
    log=source/"train_console.log"
    if log.is_file():shutil.copy2(log,target/log.name)
    save_json(target/"checkpoint_carry.json",report)
    return report


def inherit_retry(name,run,cfg,sample_counts):
    """Only inherit within the identical dataset/model/LR/epoch trial."""
    run=Path(run);reports=[]
    new_model=next(m for m in cfg["models"] if m["name"]==name)
    for task in ("det","rec"):
        target=run/name/task
        if checkpoint_epoch(target):continue
        candidates=[]
        for prior in run.parent.glob("attempt_*"):
            if prior==run or not (prior/"profile.json").is_file():continue
            old=read_json(prior/"profile.json")
            if (old["dataset_fingerprint"]!=cfg["dataset_fingerprint"]
                or old["trial_context"]["spec"]!=cfg["trial_context"]["spec"]):
                continue
            path=prior/name/task
            epoch=checkpoint_epoch(path)
            if epoch:candidates.append((epoch,path,old))
        if not candidates:continue
        _,source,old=max(candidates,key=lambda item:item[0])
        old_model=next(m for m in old["models"] if m["name"]==name)
        key=f"{task}_batch"
        report=carry_checkpoint(source,target,old_model["training"][key],
                                new_model["training"][key],sample_counts[task])
        if report:reports.append(report)
    return reports
