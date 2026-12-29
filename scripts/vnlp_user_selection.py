"""Publish and retain an explicit validation-based user selection without retraining."""

import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PROFILE=ROOT/"configs/ocr/vnlp_training.json"
PIN_CONFIG=ROOT/"configs/ocr/vnlp_selection_pins.json"


def load_pin(name):
    if not PIN_CONFIG.is_file():return None
    value=json.loads(PIN_CONFIG.read_text(encoding="utf-8")).get("pins",{}).get(name)
    if value is None:return None
    cfg=json.loads(PROFILE.read_text(encoding="utf-8"))
    if value["dataset_fingerprint"]!=cfg["dataset_fingerprint"]:return None
    if value["selection_split"]!="val" or value["test_used"] or value["precision"]!="FP32":
        raise ValueError("User selection must be FP32 and use validation only")
    return value


def reuse_user_pin(name="VietLPR_v1"):
    pin=load_pin(name)
    if pin is None:return False
    from ocr.adaptation.common import validate_frozen,digest
    from ocr.adaptation.search import profile,study
    with profile(PROFILE):
        state=validate_frozen(name)
        if state["details"].get("study_id")!=study()[2]:
            raise ValueError("User-pinned model retained; migrate its study metadata explicitly before continuing")
        if state["details"].get("user_selection",{}).get("pin_sha256")!=digest(PIN_CONFIG):
            raise ValueError("User pin is not published; run scripts/vnlp_user_selection.py --apply")
        if state["details"]["val_scores"]!=pin["scores"]:
            raise ValueError("Published validation scores disagree with user selection")
        for task,spec in pin["artifacts"].items():
            if state["files"][f"onnx/{task}.onnx"]!=spec["sha256"]:
                raise ValueError("Published artifact disagrees with user selection")
    print(f"USER_SELECTION_REUSED {name}: ACC={pin['scores']['ACC']:.4f}% CER={pin['scores']['CER']:.4f}%",flush=True)
    return True


def apply_pin(name="VietLPR_v1"):
    import cv2
    import psutil
    from ocr.config import save_json
    from ocr.adaptation.common import validate_frozen,digest,check_fp32,code_signature
    from ocr.adaptation.search import profile
    from ocr.adaptation.runtime import pipeline_from_directory
    from ocr.adaptation.data import rows
    from ocr.metrics import text_scores
    from ocr.data import image
    from ocr.paddle_suite_state import model_lock
    pin=load_pin(name)
    if pin is None:raise ValueError("No pin for this dataset/model")
    run=ROOT/"runs/ocr_vnlp"
    if not run.resolve().is_relative_to(Path("D:/training").resolve()):raise ValueError("Unexpected physical storage")
    with profile(PROFILE),model_lock(run/"user_selection"):
        old=validate_frozen(name)
        if old["details"].get("user_selection",{}).get("pin_sha256")==digest(PIN_CONFIG):
            reuse_user_pin(name);return
        report_path=ROOT/pin["source_report"]
        report=json.loads(report_path.read_text(encoding="utf-8"))
        pair=next(r for r in report["results"] if r["det"]==pin["det_candidate"] and r["rec"]==pin["rec_candidate"])
        if pair["scores"]!=pin["scores"]:raise ValueError("Recorded pair does not match the explicit choice")
        target=run/name;staged=run/f"{name}_user_pin_pending"
        stamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc")
        archive=run/"selection_history"/name/f"{stamp}_before_user_cer_pin"
        audit=run/"audits/user_selections"/stamp
        for path in (target,staged,archive,audit):
            if not path.resolve().is_relative_to(run.resolve()):raise ValueError("Publication escaped the run root")
        if staged.exists():raise FileExistsError("Unfinished pin publication; inspect staging before retrying")
        audit.mkdir(parents=True,exist_ok=False)
        shutil.copytree(target,staged)
        provenance={}
        for task,spec in pin["artifacts"].items():
            source=ROOT/spec["source"]
            if digest(source)!=spec["sha256"]:raise ValueError("Source artifact SHA changed")
            check_fp32(source)
            if json.loads((source.parent/"lpr_config.json").read_text())!=json.loads((staged/"onnx/lpr_config.json").read_text()):
                raise ValueError("Component inference settings differ")
            shutil.copy2(source,staged/"onnx"/f"{task}.onnx")
            provenance[task]={"source_onnx":str(source),"sha256":spec["sha256"],
                "training_config":json.loads((source.parent/"config.json").read_text(encoding="utf-8")),
                "export_check":json.loads((source.parent/"export_check.json").read_text())[task]}
        cfg=json.loads((staged/"onnx/config.json").read_text(encoding="utf-8"))
        cfg["selected_component_provenance"]=provenance
        cfg["run_dir"]=str(target)
        for task in ("det","rec"):
            for key in (f"{task}_epochs",f"{task}_batch",f"{task}_lr"):
                cfg["train"][key]=provenance[task]["training_config"]["train"][key]
        save_json(staged/"onnx/config.json",cfg)
        save_json(staged/"onnx/export_check.json",{task:v["export_check"] for task,v in provenance.items()})
        psutil.Process().cpu_affinity([8,10]);cv2.setNumThreads(1)
        infer=pipeline_from_directory(staged,4)
        val=rows("val");predictions=[]
        for index,row in enumerate(val):
            predictions.append(infer(image(row["path"]))["text"])
            if index%500==0:print(f"USER_PIN_VALIDATION {index}/{len(val)}",flush=True)
        actual=text_scores(predictions,[row["text"] for row in val])
        if actual!=pin["scores"]:raise ValueError(f"Production adapter disagrees with selected pair: {actual}")
        del infer
        save_json(audit/"validation.json",{"scores":actual,"selection_split":"val","test_used":False})
        save_json(audit/"predictions.json",[{"relative":r["relative"],"reference":r["text"],"prediction":p} for r,p in zip(val,predictions)])
        updated=copy.deepcopy(old);details=updated["details"]
        details["selected_trial_before_user_pin"]=details["selected_trial"]
        details["selected_trial"]={"status":"complete","name":name,"folder":str(target),"scores":actual,
            "components":provenance,"spec":{"method":"explicit user-pinned validation pair","pairs_evaluated":len(report["results"])},"smoke_only":False}
        details["actual_training_config"]={"components":{t:v["training_config"] for t,v in provenance.items()}}
        details["val_scores"]=actual
        details["user_selection"]={"pin_file":str(PIN_CONFIG.relative_to(ROOT)),"pin_sha256":digest(PIN_CONFIG),
            "decision":pin["decision"],"dataset_fingerprint":pin["dataset_fingerprint"],"test_used":False,
            "det_candidate":pin["det_candidate"],"rec_candidate":pin["rec_candidate"],"validation_audit":str(audit),"rollback":str(archive)}
        details["completed_review"]["selected_pair"]=pair
        details["completed_review"]["selection_override"]=details["user_selection"]
        details["claim"]="Explicit user-pinned lower-CER pair; other models retain the existing selection policy."
        updated["files"]={p.relative_to(staged).as_posix():digest(p) for p in sorted((staged/"onnx").glob("*")) if p.is_file()}
        updated["export_code_signature"]=code_signature()
        save_json(staged/"frozen.json",updated);save_json(staged/"selection.json",details)
        archive.parent.mkdir(parents=True,exist_ok=True)
        target.rename(archive)
        try:
            staged.rename(target)
            reuse_user_pin(name)
        except BaseException:
            if target.exists():target.rename(audit/"failed_publication")
            archive.rename(target)
            raise
        save_json(audit/"publication.json",{"status":"complete","scores":actual,"pin":pin,"rollback":str(archive),
            "study_id":details["study_id"],"paddle_training_interrupted":False})
        print("USER_PIN_PUBLISHED",json.dumps(actual),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--apply",action="store_true")
    if parser.parse_args().apply:apply_pin()
    else:reuse_user_pin()
