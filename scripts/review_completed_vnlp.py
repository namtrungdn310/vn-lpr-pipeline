"""Validation-only audit of completed VNLP models, isolated from the live study."""

import argparse
import copy
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["VN_LPR_OCR_CONFIG"] = str(ROOT / "configs/ocr/vnlp_training.json")
os.environ["CUDA_VISIBLE_DEVICES"] = "0" if "polish" in sys.argv else "-1"
os.environ["KERAS_BACKEND"] = "torch"
os.environ["PYTHONIOENCODING"] = "utf-8"
OUT = ROOT / "runs/ocr_vnlp/audits/completed_models_20261130"


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def polish_config(original, destination, factor):
    if factor not in (.1,.03):
        raise ValueError("Only the two predeclared low-LR supplements are allowed")
    cfg=copy.deepcopy(original)
    cfg["run_dir"]=str(Path(destination).resolve())
    cfg["train"].update(det_epochs=30,rec_epochs=30,det_lr=.002*factor,rec_lr=.0015*factor)
    return cfg


def setup(cores):
    import psutil
    import torch
    import cv2
    psutil.Process().cpu_affinity(cores)
    torch.set_num_threads(len(cores))
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)


def cct_epoch_zero():
    setup([6, 8])
    import numpy as np
    from ocr.adaptation.cct import imports
    from ocr.adaptation.sources import asset
    from ocr.adaptation.common import prepared_directory, validate_frozen
    from ocr.metrics import text_scores
    keras, load_config, Dataset = imports()
    plate = load_config(asset("cct_s_v1_global_plate_config.yaml"))
    dataset = Dataset(prepared_directory()/"val_cct.csv", plate, 64, shuffle=False, workers=0)
    native = keras.models.load_model(asset("cct_s_v1_global.keras"), compile=False).cpu()
    refs, pred = [], []
    for i in range(len(dataset)):
        x, y = dataset[i]
        output = native.predict_on_batch(x)
        if isinstance(output, dict):
            output = output["plate"]
        indices = np.asarray(output).reshape(-1, 9, len(plate.alphabet)).argmax(-1)
        pred.extend("".join(plate.alphabet[int(j)] for j in r).rstrip(plate.pad_char) for r in indices)
        refs.extend("".join(plate.alphabet[int(j)] for j in r).rstrip(plate.pad_char) for r in y["plate"].argmax(-1))
        print("CCT_EPOCH0", min((i+1)*64, len(dataset.annotations)), "/", len(dataset.annotations), flush=True)
    selected = validate_frozen("CCT_S_VN")
    scores = text_scores(pred, refs)
    result = {"selection_split":"val", "test_used":False, "epoch":0, "scores":scores,
              "selected_scores":selected["details"]["val_scores"],
              "beats_selected":(scores["ACC"],-scores["CER"]) >
                               (selected["details"]["val_scores"]["ACC"],-selected["details"]["val_scores"]["CER"])}
    save("cct_epoch0.json", result)
    save("cct_epoch0_predictions.json", [{"GT":g,"prediction":p} for g,p in zip(refs,pred)])
    print("CCT_RESULT", json.dumps(result), flush=True)


def viet_pairs():
    setup([10])
    from ocr.adaptation.common import read_json, directory, validate_frozen, digest
    from ocr.adaptation.data import rows
    from ocr.data import image
    from ocr.metrics import text_scores, normalize
    from third_party.VietLPR_v2.inference import LPR
    from ocr.export import export
    selected = validate_frozen("VietLPR_v1")
    folder = Path(selected["details"]["selected_trial"]["folder"])
    trials = folder.parents[2]
    candidates = {f"initial_{i}_best":trials/f"initial_{i}"/"attempt_0/VietLPR_v1/onnx" for i in (1,2,3)}
    # Export retained EMA-last checkpoints without overwriting any selected artifact.
    stage = OUT / "viet_last"
    stage.mkdir(parents=True, exist_ok=True)
    import torch
    for task in ("det", "rec"):
        ck = torch.load(folder/f"{task}_last.pth", map_location="cpu", weights_only=False)
        torch.save(ck, stage/f"{task}_best.pth")
    cfg = copy.deepcopy(ck["cfg"])
    cfg["run_dir"] = str(stage.resolve())
    export(cfg)
    candidates["initial_2_last"] = stage/"onnx"
    for extra in sorted(OUT.glob("polish_*/onnx")):
        if (extra.parent/"complete.json").is_file():
            candidates[extra.parent.name] = extra
    for path in candidates.values():
        assert read_json(path/"lpr_config.json") == read_json(folder/"onnx/lpr_config.json")
        frozen=path.parent/"frozen.json"
        if frozen.is_file():
            expected=read_json(frozen)["files"]
            for task in ("det","rec"):
                if digest(path/f"{task}.onnx")!=expected[f"onnx/{task}.onnx"]:
                    raise ValueError(f"Retained candidate changed: {path}/{task}")
    val = rows("val")
    pixels = [image(r["path"]) for r in val]
    refs = [r["text"] for r in val]
    results = []
    all_predictions = {}
    for det_name, det_path in candidates.items():
        detector = LPR(str(det_path/"det.onnx"), str(folder/"onnx/rec.onnx"),
                       str(det_path/"lpr_config.json"), threads=1)
        crops = [[detector.crop(p,q) for q,_ in detector.detect(p)] for p in pixels]
        print("CACHED_DET", det_name, len(crops), flush=True)
        for rec_name, rec_path in candidates.items():
            infer = LPR(str(det_path/"det.onnx"),str(rec_path/"rec.onnx"),
                        str(det_path/"lpr_config.json"),threads=1)
            pred = [normalize("".join(t for t,_ in infer.recognize(c))) if c else "" for c in crops]
            score = text_scores(pred,refs)
            results.append({"det":det_name,"rec":rec_name,"scores":score,
                            "det_onnx":str(det_path/"det.onnx"),"rec_onnx":str(rec_path/"rec.onnx")})
            all_predictions[det_name+"+"+rec_name] = pred
            print("VIET_PAIR",det_name,rec_name,json.dumps(score),flush=True)
            save("viet_pairs_partial.json",results)
    # Stable tie-breaking favors the published baseline.
    results.sort(key=lambda r:(r["det"]!="initial_2_best" or r["rec"]!="initial_2_best"))
    winner = max(results,key=lambda r:(r["scores"]["ACC"],-r["scores"]["CER"]))
    baseline = next(r for r in results if r["det"]==r["rec"]=="initial_2_best")
    assert baseline["scores"] == selected["details"]["val_scores"]
    filename = "viet_pairs_final.json" if len(candidates)>4 else "viet_pairs.json"
    save(filename,{"selection_split":"val","test_used":False,"samples":len(val),
        "baseline":baseline,"winner":winner,"results":results,
        "beats_selected":(winner["scores"]["ACC"],-winner["scores"]["CER"])>
                         (baseline["scores"]["ACC"],-baseline["scores"]["CER"])})
    save("viet_pair_predictions.json",{"references":refs,"predictions":all_predictions})


def polish(factor):
    setup([0,2,4,6])
    import threading
    import time
    import torch
    from ocr.adaptation.common import validate_frozen, digest
    import ocr.train_torch as native
    from ocr.export import export
    from scripts.paddle_training_worker import memory_status, unsafe_memory
    selected=validate_frozen("VietLPR_v1")
    original=Path(selected["details"]["selected_trial"]["folder"])
    dest=OUT/f"polish_{factor:g}"
    if (dest/"complete.json").is_file():
        print("POLISH_ALREADY_COMPLETE",factor,flush=True)
        return
    dest.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Supplemental training requires the RTX GPU")
    cfg=polish_config(torch.load(original/"det_best.pth",map_location="cpu",weights_only=False)["cfg"],dest,factor)
    spec={"factor":factor,"epochs_per_task":30,"warm_start":str(original),"cfg":cfg,
          "source_weight_sha256":{t:digest(original/f"{t}_best.pth") for t in ("det","rec")},
          "selection_split":"val","test_used":False,
          "reason":"Original early stopping occurred before low-LR phase; two remaining bounded trials."}
    profile=dest/"polish_profile.json"
    if profile.exists() and json.loads(profile.read_text(encoding="utf-8"))!=spec:
        raise ValueError("Supplemental profile changed; refuse ambiguous resume")
    profile.write_text(json.dumps(spec,indent=2)+"\n",encoding="utf-8")
    stop=threading.Event()
    def guard():
        strikes=0
        while not stop.wait(5):
            m=memory_status();strikes=strikes+1 if unsafe_memory(m) else 0
            (dest/"memory_live.json").write_text(json.dumps(m),encoding="utf-8")
            if strikes>=3:
                print("SUPPLEMENT_MEMORY_GUARD: stopped; retained latest native checkpoint",flush=True)
                os._exit(86)
    threading.Thread(target=guard,daemon=True).start()
    original_builder=native.build_model
    def warm_builder(config,task):
        model=original_builder(config,task)
        ck=torch.load(original/f"{task}_best.pth",map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model"])
        return model
    native.build_model=warm_builder
    try:
        for task in ("det","rec"):
            (dest/"state.json").write_text(json.dumps({"status":"training","task":task,"factor":factor}),encoding="utf-8")
            print("SUPPLEMENT_TRAIN",factor,task,"epochs=30",flush=True)
            native.train(cfg,task,device="cuda",resume=True)
        native.build_model=original_builder
        print("SUPPLEMENT_EXPORT",factor,flush=True)
        export(cfg)
        (dest/"complete.json").write_text(json.dumps({"status":"complete",**spec}),encoding="utf-8")
        print("SUPPLEMENT_COMPLETE",factor,flush=True)
    finally:
        native.build_model=original_builder
        stop.set()


def schedules():
    setup([10])
    import torch
    import math
    from ocr.adaptation.common import read_json, directory, validate_frozen
    result = {"selection_split":"val","test_used":False,"models":{}}
    for name in ("VietLPR_v1","CCT_S_VN"):
        s=validate_frozen(name)["details"]
        w=s["selected_trial"]
        summary={"scores":s["val_scores"],"trials":s["trials_attempted"],"tasks":{}}
        for task,h in w["curves"].items():
            best=max(h,key=lambda r:r.get("score",r.get("ACC",0)))
            summary["tasks"][task]={"best_epoch":best["epoch"],"last_epoch":h[-1]["epoch"],
                                   "epochs_after_best":h[-1]["epoch"]-best["epoch"]}
            if name=="VietLPR_v1":
                ck=torch.load(Path(w["folder"])/f"native/{task}_last.pth",map_location="cpu",weights_only=False)
                initial=w["spec"][f"base_{task}_lr"]*w["spec"]["factor"]
                summary["tasks"][task].update(lr_at_stop=ck["opt"]["param_groups"][0]["lr"],
                    initial_lr=initial,lr_fraction_at_stop=ck["opt"]["param_groups"][0]["lr"]/initial,
                    native_stopped_epoch=ck["epoch"]+1,stopped_due_to_patience=ck["bad"]>=20)
        result["models"][name]=summary
    save("schedule_review.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("task",choices=("cct","viet","schedules","polish"))
    parser.add_argument("--factor",type=float,choices=(.1,.03))
    args=parser.parse_args()
    if args.task=="polish":
        if args.factor is None:parser.error("polish requires --factor")
        polish(args.factor)
    else:
        {"cct":cct_epoch_zero,"viet":viet_pairs,"schedules":schedules}[args.task]()
