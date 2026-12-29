"""Notebook-owned sequential review, optional fine-tuning, then Paddle recovery."""

import copy
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/ocr_vnlp/audits/completed_models_20261130"
PROFILE=ROOT/"configs/ocr/vnlp_training.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".pending.json")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


def _run(arguments,label):
    command=[str(ROOT/".venv-train-torch/Scripts/python.exe"),"-u",str(ROOT/"scripts/review_completed_vnlp.py"),*arguments]
    log=OUT/f"{label}.log"
    with log.open("a",encoding="utf-8") as stream:
        with subprocess.Popen(command,cwd=ROOT,env={**os.environ,"PYTHONIOENCODING":"utf-8"},
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                              encoding="utf-8",errors="replace") as process:
            try:
                for line in process.stdout:
                    stream.write(line);stream.flush()
                    if (line.startswith(("SUPPLEMENT_","CCT_RESULT","VIET_PAIR","CACHED_DET"))
                            or re.match(r"^\[(det|rec)\s+\d+\]",line)):
                        print(line.rstrip(),flush=True)
                return process.wait()==0
            except KeyboardInterrupt:
                subprocess.run(["taskkill","/PID",str(process.pid),"/T","/F"],capture_output=True)
                raise


def publish_review(report):
    from ocr.adaptation.common import validate_frozen,digest,check_fp32,code_signature
    root=ROOT/"runs/ocr_vnlp"
    if not root.resolve().is_relative_to(Path("D:/training").resolve()):
        raise ValueError("Unapproved physical storage")
    cct=validate_frozen("CCT_S_VN")
    write(OUT/"CCT_frozen_before_review.json",cct)
    cct["details"]["completed_review"]={"epoch0":report["cct_epoch0"],"test_used":False,
        "decision":"retain fine-tuned winner: epoch0 is worse, three LR trials tie and lower-LR probe is worse"}
    write(root/"CCT_S_VN/frozen.json",cct)
    write(root/"CCT_S_VN/selection.json",cct["details"])
    from scripts.vnlp_user_selection import reuse_user_pin
    if reuse_user_pin("VietLPR_v1"):
        return {"retained_user_selection":"VietLPR_v1","automatic_replacement":False}
    old=validate_frozen("VietLPR_v1")
    pairs=report["viet_pairs"]
    winner=pairs["winner"]
    better=(winner["scores"]["ACC"],-winner["scores"]["CER"])>(old["details"]["val_scores"]["ACC"],-old["details"]["val_scores"]["CER"])
    if not better:
        old["details"]["completed_review"]={"report":str(OUT/"review_complete.json"),"decision":"retain baseline", "test_used":False}
        write(root/"VietLPR_v1/frozen.json",old)
        write(root/"VietLPR_v1/selection.json",old["details"])
        return "retained baseline"
    target=root/"VietLPR_v1"
    staged=root/"VietLPR_v1_review_pending"
    if staged.exists():
        raise FileExistsError("Unfinished prior publication; inspect it before retrying")
    shutil.copytree(target,staged)
    provenance={}
    for task in ("det","rec"):
        source=Path(winner[f"{task}_onnx"])
        check_fp32(source)
        shutil.copy2(source,staged/"onnx"/f"{task}.onnx")
        provenance[task]={"source_onnx":str(source),"sha256":digest(source),
            "training_config":read(source.parent/"config.json"),
            "export_check":read(source.parent/"export_check.json")[task]}
    inference_config=read(staged/"onnx/config.json")
    inference_config["selected_component_provenance"]=provenance
    write(staged/"onnx/config.json",inference_config)
    write(staged/"onnx/export_check.json",{t:p["export_check"] for t,p in provenance.items()})
    updated=copy.deepcopy(old)
    details=updated["details"]
    details["selected_trial_before_component_review"]=details["selected_trial"]
    details["selected_trial"]={"status":"complete","name":"VietLPR_v1",
        "folder":str(target),"scores":winner["scores"],"components":provenance,
        "spec":{"method":"whole-pipeline validation component selection","pairs":len(pairs["results"])},
        "smoke_only":False}
    details["actual_training_config"]={"components":{t:p["training_config"] for t,p in provenance.items()}}
    details["val_scores"]=winner["scores"]
    details["trials_attempted"]=3+len(report["supplemental_trials"])
    details["completed_review"]={"report":str(OUT/"review_complete.json"),"pairs_evaluated":len(pairs["results"]),
        "selected_pair":winner,"test_used":False,"supplemental_trials":report["supplemental_trials"],
        "script_sha256":digest(ROOT/"scripts/review_completed_vnlp.py")}
    details["claim"]="best whole-pipeline validation pair among retained checkpoint candidates and two bounded low-LR supplements; not a global optimum"
    updated["files"]={p.relative_to(staged).as_posix():digest(p) for p in sorted((staged/"onnx").glob("*")) if p.is_file()}
    updated["export_code_signature"]=code_signature()
    write(staged/"frozen.json",updated)
    write(staged/"selection.json",details)
    archive=root/"selection_history/VietLPR_v1"/datetime.now().strftime("%Y%m%d_%H%M%S_before_completed_review")
    archive.parent.mkdir(parents=True,exist_ok=True)
    for p in (target,staged,archive.parent):
        if not p.resolve().is_relative_to(root.resolve()):raise ValueError("Publication path escaped run root")
    target.rename(archive)
    try:staged.rename(target)
    except BaseException:
        archive.rename(target)
        raise
    validate_frozen("VietLPR_v1")
    return {"promoted":winner,"rollback":str(archive)}


def recover_paddle():
    root=ROOT/"runs/ocr_vnlp"
    trial=root/"tuning/a3b81cf8253e62da/PP-OCRv4_mobile/initial_1"
    state=trial/"attempt_0/result.json"
    if state.exists() and read(state).get("failure_kind")=="oom":
        guard=trial/"attempt_0/PP-OCRv4_mobile/det/memory_guard_stopped.json"
        if not guard.exists():raise ValueError("Paddle failure was not the reviewed host-memory interruption")
        archive=root/"recovery"/datetime.now().strftime("%Y%m%d_%H%M%S_after_completed_review")
        archive.mkdir(parents=True,exist_ok=False)
        for p in (trial,archive):
            if not p.resolve().is_relative_to(Path("D:/training").resolve()):raise ValueError("Unsafe recovery path")
        state.rename(archive/"result_before_review.json")
        guard.rename(archive/"memory_guard_stopped.json")
        if (trial/"attempt_1").exists():
            (trial/"attempt_1").rename(archive/"attempt_1_interrupted_before_training")
        print("PADDLE_RECOVERED: reuse latest checkpoint in attempt_0; replay unfinished epoch",flush=True)


def run_review():
    os.environ["VN_LPR_OCR_CONFIG"]=str(PROFILE)
    from scripts.vnlp_user_selection import reuse_user_pin
    if reuse_user_pin("VietLPR_v1"):
        recover_paddle()
        return
    OUT.mkdir(parents=True,exist_ok=True)
    marker=OUT/"review_complete.json"
    if marker.exists() and read(marker).get("status")=="complete":
        recover_paddle()
        print("Completed-model review already complete",flush=True)
        return
    if marker.exists() and read(marker).get("status")=="publishing":
        # A restart after publication but before writing the completion marker
        # must not attempt to fine-tune a hybrid ONNX-only selected directory.
        from ocr.adaptation.common import validate_frozen
        published=validate_frozen("VietLPR_v1")
        review=published["details"].get("completed_review",{})
        if review.get("report")==str(marker):
            recover_paddle()
            completed=read(marker);completed["status"]="complete"
            write(marker,completed)
            print("Recovered completed model publication",flush=True)
            return
    print("REVIEW: CCT epoch0 + VietLPR LR schedules/component pairs, validation only",flush=True)
    if not (OUT/"cct_epoch0.json").is_file() and not _run(["cct"],"cct_epoch0"):
        raise RuntimeError("CCT epoch0 audit failed; see audit log")
    if read(OUT/"cct_epoch0.json")["beats_selected"]:
        raise RuntimeError("Pretrained CCT unexpectedly beats the selected model; inspect before publication")
    if not (OUT/"schedule_review.json").is_file() and not _run(["schedules"],"schedules"):
        raise RuntimeError("Schedule review failed")
    if not (OUT/"viet_pairs.json").is_file() and not _run(["viet"],"viet_pairs_initial"):
        raise RuntimeError("Component review failed")
    trials=[]
    for factor in (.1,.03):
        print(f"Fine-tune VietLPR supplement: LR factor {factor}, up to 30 epochs/task; original winner retained",flush=True)
        success=_run(["polish","--factor",str(factor)],f"polish_{factor:g}")
        trials.append({"factor":factor,"status":"complete" if success else "rejected",
                       "log":str(OUT/f"polish_{factor:g}.log")})
    if any(t["status"]=="complete" for t in trials):
        if not _run(["viet"],"viet_pairs_final"):
            raise RuntimeError("Final component selection failed; no model is promoted")
        pairs=read(OUT/"viet_pairs_final.json")
    else:pairs=read(OUT/"viet_pairs.json")
    report={"status":"publishing","selection_split":"val","test_used":False,
        "cct_epoch0":read(OUT/"cct_epoch0.json"),"schedule_review":read(OUT/"schedule_review.json"),
        "viet_pairs":pairs,"supplemental_trials":trials}
    write(marker,report)
    report["publication"]=publish_review(report)
    recover_paddle()
    report["status"]="complete"
    write(marker,report)
    print("COMPLETED_MODEL_REVIEW_DONE",json.dumps({"CCT":report["cct_epoch0"]["selected_scores"],
          "VietLPR":pairs["winner"]["scores"]}),flush=True)
