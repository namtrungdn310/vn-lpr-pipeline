"""Bounded validation acceptance for the remaining VNLP OCR models."""

import copy
from functools import wraps
import json
import os
from pathlib import Path
import threading

from ocr.config import ROOT,save_json
from .common import settings,directory,read_json,digest,freeze,validate_frozen


def policy():
    path=settings().get("quality_policy")
    value=read_json(ROOT/path) if path else None
    if value and (value["selection_split"]!="val" or value["test_used"]):
        raise ValueError("Quality selection must use validation only")
    return value


def score_key(scores):
    return scores["ACC"],-scores["CER"]


def memory_guarded(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        if not settings().get("quality_policy") or os.name!="nt":
            return function(*args,**kwargs)
        from scripts.paddle_training_worker import memory_status,unsafe_memory
        stop=threading.Event()
        def sample():
            strikes=0
            while not stop.wait(5):
                try:state=memory_status()
                except Exception as exc:
                    print(f"memory guard failed: {exc!r}",flush=True);os._exit(87)
                strikes=strikes+1 if unsafe_memory(state) else 0
                if strikes>=3:
                    print("out of memory: proactive host guard, retain latest checkpoint",flush=True)
                    os._exit(86)
        threading.Thread(target=sample,daemon=True).start()
        try:return function(*args,**kwargs)
        finally:stop.set()
    return wrapped


def prepare_baseline(base,plan,name,root):
    from .search import trial_config,profile
    from .suite import checked_run,python_for
    mp=plan["models"][name]
    cfg,run=trial_config(base,name,{**mp,"factor":1.0},root,"epoch0")
    run.mkdir(parents=True,exist_ok=True)
    config=run/"profile.json"
    if config.exists() and read_json(config)!=cfg:raise ValueError("Epoch0 profile changed")
    save_json(config,cfg)
    with profile(config):
        folder=directory(name)
        if not (folder/"frozen.json").exists():
            checked_run([python_for("paddle_export"),"-u","-B","-m","ocr.adaptation.suite","baseline","--model",name],run/"export.log")
        validate_frozen(name)
        checked_run([ROOT/".venv-benchmark/Scripts/python.exe","-u","-B","-m","ocr.adaptation.trial","--model",name],run/"val.log")
        assessment=read_json(folder/"assessment.json")
    record={"status":"complete","name":name,"spec":{"epochs":0,"factor":1.0},
        "folder":str(folder),"profile":str(config),"scores":assessment["scores"],
        "curves":{},"smoke_only":False,"baseline_only":True}
    save_json(run/"result.json",record)
    print(name,"EPOCH0",record["scores"],flush=True)
    return record


def select_paddle(name,trials,baseline,root,plan):
    """Delegate CPU inference to the benchmark environment after GPU training exits."""
    from .search import best_trial
    from .suite import checked_run
    model_dir=root/name
    eligible=[r for r in trials if r.get("status")=="complete"]
    if baseline:eligible.insert(0,baseline)
    if not eligible:return best_trial(trials)
    request=model_dir/"component_request.json"
    save_json(request,{"name":name,"candidates":eligible,"policy":policy(),
                       "base_config":settings(),"base_study":root.name})
    checked_run([ROOT/".venv-benchmark/Scripts/python.exe","-u","-B","-m",
                 "ocr.adaptation.quality","--request",request],model_dir/"component_selection.log")
    result=read_json(model_dir/"component_result.json")
    print(name,"WHOLE_PIPELINE_SELECTED",result["scores"],flush=True)
    return result


def evaluate_components(request):
    import numpy as np
    import cv2
    from ocr.data import image
    from ocr.metrics import text_scores,normalize
    from ocr.paddle_suite_runtime import PaddlePipeline
    from third_party.PaddleOCR_suite.processors import DBPostProcess
    from .data import rows
    from .search import profile,convergence
    cv2.setNumThreads(1)
    value=read_json(request);name=value["name"];candidates=value["candidates"]
    ledger=Path(request).parent/"component_progress.json"
    val=rows("val");pixels=[image(r["path"]) for r in val];refs=[r["text"] for r in val]
    artifacts=[]
    expected_smoke=bool(settings().get("smoke_limit"))
    for record in candidates:
        with profile(record["profile"]):frozen=validate_frozen(name)
        if bool(frozen.get("smoke_only"))!=expected_smoke:
            raise ValueError("Do not mix smoke and full-training component candidates")
        artifacts.append((record,frozen))
    resize=read_json(Path(candidates[0]["folder"])/"onnx/runtime.json")["resize"]
    records=[]
    for di,(det_record,det_frozen) in enumerate(artifacts):
        det_folder=Path(det_record["folder"])
        detector=PaddlePipeline(det_folder,resize,settings()["benchmark"]["threads"])
        native=detector.pre.default_postprocess
        thresholds=[]
        for threshold in value["policy"]["paddle"]["box_thresholds"]:
            number=float(native["box_thresh"] if threshold=="native" else threshold)
            if number not in thresholds:thresholds.append(number)
        cached={b:[] for b in thresholds}
        for i,pix in enumerate(pixels):
            raw,shapes=detector.detect_raw(pix)
            for box_thresh in thresholds:
                post={**native,"box_thresh":box_thresh}
                boxes,_=DBPostProcess(**post)(raw,shapes)
                boxes=detector.sort(boxes[0])
                cached[box_thresh].append([c for q in boxes if (c:=detector.cropper.get_minarea_rect_crop(pix,q)).size])
            if i%100==0:save_json(ledger,{"stage":"det","candidate":di+1,"candidates":len(artifacts),"image":i,"images":len(val)})
        for ri,(rec_record,rec_frozen) in enumerate(artifacts):
            rec_folder=Path(rec_record["folder"])
            recognizer=PaddlePipeline(rec_folder,resize,settings()["benchmark"]["threads"])
            for box_thresh in thresholds:
                decoded=[]
                for crops in cached[box_thresh]:
                    lines=[]
                    for crop in crops:
                        data=recognizer.pre.rec_input(crop)
                        out=recognizer.rec.run(None,{recognizer.rec.get_inputs()[0].name:data})[0]
                        if not np.isfinite(out).all():raise ValueError("non-finite component validation output")
                        text,confidence=recognizer.pre.decoder([out])
                        lines.append((text[0],float(confidence[0])))
                    decoded.append(lines)
                for drop in value["policy"]["paddle"]["drop_scores"]:
                    predictions=[normalize("".join(t for t,s in lines if s>=drop)) for lines in decoded]
                    scores=text_scores(predictions,refs)
                    records.append({"det_index":di,"rec_index":ri,"box_thresh":box_thresh,"drop_score":drop,"scores":scores})
                    save_json(ledger,{"stage":"rec","det_candidate":di+1,"rec_candidate":ri+1,"candidates":len(artifacts),"evaluations":len(records)})
                    print("PAIR",di,ri,box_thresh,drop,scores,flush=True)
        del cached,detector,recognizer
    winner=max(records,key=lambda r:score_key(r["scores"]))
    det_record,det_frozen=artifacts[winner["det_index"]]
    rec_record,rec_frozen=artifacts[winner["rec_index"]]
    output=Path(request).parent/"component_winner"
    cfg=copy.deepcopy(value["base_config"])
    cfg["run_dir"]=output.relative_to(ROOT).as_posix()
    cfg["prepared_data_dir"]="runs/ocr_vnlp/data"
    cfg["trial_context"]={"model":name,"trial":"component_winner","attempt":0,"smoke":False,
                           "spec":{"selection_split":"val","native_best_pairs":len(artifacts)**2}}
    config=output/"profile.json";save_json(config,cfg)
    folder=output/name
    (folder/"onnx").mkdir(parents=True,exist_ok=True)
    for task,record in (("det",det_record),("rec",rec_record)):
        src=Path(record["folder"])
        for file in (f"{task}.onnx",f"{task}.yml"):
            import shutil
            shutil.copy2(src/"onnx"/file,folder/"onnx"/file)
        (folder/"source"/task).mkdir(parents=True,exist_ok=True)
        shutil.copy2(src/"onnx"/f"{task}.yml",folder/"source"/task/"inference.yml")
    post={**PaddlePipeline(Path(det_record["folder"]),resize,1).pre.default_postprocess,"box_thresh":winner["box_thresh"]}
    save_json(folder/"onnx/runtime.json",{"family":"paddle","resize":resize,"postprocess":post,"drop_score":winner["drop_score"]})
    summary={"selection_split":"val","test_used":False,"samples":len(val),"status":"passed",
        "pretrained_epoch0":next((r["scores"] for r in candidates if r.get("baseline_only")),None),
        "trained_trials":sum(not r.get("baseline_only",False) for r in candidates),
        "pairs_evaluated":len(artifacts)**2,"pipeline_evaluations":len(records),"selected":winner,
        "epoch0_components_selected":{"det":bool(det_record.get("baseline_only")),"rec":bool(rec_record.get("baseline_only"))},
        "recipes":value["policy"]["paddle"],"policy_sha256":digest(ROOT/settings()["quality_policy"])}
    with profile(config):
        # Full selected pipeline is evaluated again through the production adapter.
        frozen=freeze(name,{"quality_checks":summary,"component_training_configs":{
            "det":det_frozen["training_config"],"rec":rec_frozen["training_config"]},
            "conversion_checks":{"det":det_frozen["details"]["conversion_checks"],"rec":rec_frozen["details"]["conversion_checks"]}})
        from .runtime import pipeline
        infer=pipeline(name,settings()["benchmark"]["threads"])
        actual=text_scores([infer(p)["text"] for p in pixels],refs)
        if actual!=winner["scores"]:raise ValueError("Selected pipeline disagrees with cached component evaluation")
    component_convergence={}
    for task,record in (("det",det_record),("rec",rec_record)):
        component_convergence[task]="pretrained_epoch0_selected" if record.get("baseline_only") else convergence(
            {task:record.get("curves",{}).get(task,[])},record["spec"]["epochs"])[task]
    result={"status":"complete","name":name,"folder":str(folder),"profile":str(config),
        "spec":{"epochs":max(det_record["spec"]["epochs"],rec_record["spec"]["epochs"]),"selection":"whole_pipeline_components"},"scores":winner["scores"],
        "curves":{},"smoke_only":expected_smoke,"quality_checks":summary,
        "component_source_folders":[det_record["folder"],rec_record["folder"]],
        "component_convergence":component_convergence}
    save_json(Path(request).parent/"component_matrix.json",records)
    save_json(Path(request).parent/"component_result.json",result)


def verify_quality(models):
    if not settings().get("quality_policy"):return
    for name,model in models.items():
        if name in ("VietLPR_v1","CCT_S_VN"):
            if not model["details"].get("completed_review"):
                raise ValueError(f"{name} requires completed validation review")
        elif model["details"].get("quality_checks",{}).get("status")!="passed":
            raise ValueError(f"{name} has not passed the declared quality checks")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--request",type=Path,required=True)
    evaluate_components(parser.parse_args().request)
