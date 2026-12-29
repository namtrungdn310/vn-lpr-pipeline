"""Tìm cấu hình có giới hạn bằng val; mỗi ứng viên có profile và checkpoint riêng."""

import copy
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import argparse

from ocr.config import ROOT, save_json
from ocr.paddle_suite_state import model_lock
from .common import (
    settings,
    directory,
    read_json,
    digest,
    freeze,
    validate_frozen,
    code_signature,
)
from .suite import checked_run, python_for

PLAN = ROOT / "configs/ocr/vnlp_automation.json"


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@contextmanager
def profile(path):
    old = os.environ.get("VN_LPR_OCR_CONFIG")
    os.environ["VN_LPR_OCR_CONFIG"] = str(path)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("VN_LPR_OCR_CONFIG", None)
        else:
            os.environ["VN_LPR_OCR_CONFIG"] = old


def study():
    cfg = settings()
    plan = read_json(PLAN)
    if cfg.get("quality_policy"):
        declared=read_json(ROOT/cfg["quality_policy"])
        if plan["initial_trials_per_model"]+plan["adaptive_trials_per_model"]>declared["maximum_trained_trials_per_model"]:
            raise ValueError("Training search exceeds the declared quality budget")
    if (
        plan["selection_split"] != "val"
        or plan["initial_trials_per_model"] != 3
        or set(plan["models"]) != {m["name"] for m in cfg["models"]}
        or any(len(m["lr_factors"]) != 3 for m in plan["models"].values())
    ):
        raise ValueError("Search plan phải giữ val và đủ ba cấu hình ban đầu/bảy model")
    identity = {"base_config": cfg, "plan": plan, "code_signature": code_signature()}
    key = signature(identity)[:16]
    root = ROOT / "runs/ocr_vnlp/tuning" / key
    root.mkdir(parents=True, exist_ok=True)
    save_json(
        root / "study.json",
        {"study_id": key, **identity, "selection_split": "val", "test_used": False},
    )
    return cfg, plan, key, root


def trial_config(base, name, spec, root, number, attempt=0, smoke=False):
    cfg = copy.deepcopy(base)
    m = next(m for m in cfg["models"] if m["name"] == name)
    run = root / name / number / f"attempt_{attempt}"
    cfg["run_dir"] = run.relative_to(ROOT).as_posix()
    cfg["trial_context"] = {
        "model": name,
        "trial": number,
        "attempt": attempt,
        "spec": spec,
        "smoke": smoke,
    }
    cfg["prepared_data_dir"] = (
        "runs/ocr_vnlp/data"
        if not smoke
        else root.relative_to(ROOT).as_posix() + "/smoke_data"
    )
    epochs = 1 if smoke else spec["epochs"]
    batch_factor = 2**attempt
    effective = {**cfg["training"], **m.get("training", {})}
    training = {
        **effective,
        "epochs": epochs,
        "det_batch": max(
            1, (2 if smoke else effective["det_batch"]) // batch_factor
        ),
        "rec_batch": max(
            1, (4 if smoke else effective["rec_batch"]) // batch_factor
        ),
    }
    factor = spec["factor"]
    if m["family"] == "paddle":
        training["paddle_lr_scale"] = factor
    elif m["family"] != "vietlpr":
        training["lr"] = spec["base_lr"] * factor
    m["training"] = training
    if m["family"] == "vietlpr":
        m["source_training"] = {
            "det_epochs": epochs,
            "rec_epochs": epochs,
            "det_lr": spec["base_det_lr"] * factor,
            "rec_lr": spec["base_rec_lr"] * factor,
            "det_batch": training["det_batch"],
            "rec_batch": training["rec_batch"],
        }
    if smoke:
        cfg["smoke_limit"] = read_json(PLAN)["smoke_samples"]
    return cfg, run


def best_trial(trials):
    valid = [r for r in trials if r.get("status") == "complete"]
    if not valid:
        raise RuntimeError(
            "Không có ứng viên hợp lệ; xem trial logs, không chọn model lỗi."
        )
    return max(valid, key=lambda r: (r["scores"]["ACC"], -r["scores"]["CER"]))


def convergence(curves, epochs, late_fraction=0.85):
    result = {}
    for task, history in curves.items():
        values = [
            r for r in history if any(k in r for k in ("score", "ACC")) and "epoch" in r
        ]
        if not values:
            result[task] = "insufficient_curve"
            continue
        metric = lambda r: float(r.get("score", r.get("ACC", 0)))
        best = max(values, key=metric)
        last = max(int(r["epoch"]) for r in values)
        result[task] = (
            "early_stopped"
            if last < epochs
            else "late_improvement"
            if int(best["epoch"]) >= math.ceil(epochs * late_fraction)
            else "plateau_observed"
        )
    return result or {"model": "insufficient_curve"}


def adaptive_spec(winner, trials, model_plan, plan):
    spec = copy.deepcopy(winner["spec"])
    seen = {(r["spec"]["factor"], r["spec"]["epochs"]) for r in trials}
    diagnostics = convergence(
        winner.get("curves", {}), spec["epochs"], plan["late_best_fraction"]
    )
    maximum = round(model_plan["epochs"] * plan["maximum_epoch_factor"])
    if (
        any(
            s in ("late_improvement", "insufficient_curve")
            for s in diagnostics.values()
        )
        and spec["epochs"] < maximum
    ):
        spec["epochs"] = min(
            maximum,
            max(spec["epochs"] + 1, round(spec["epochs"] * plan["extension_factor"])),
        )
        if (spec["factor"], spec["epochs"]) not in seen:
            return spec, "extend_budget_and_restart_schedule"
    successful = [r for r in trials if r.get("status") == "complete"]
    factors = [r["spec"]["factor"] for r in successful]
    factor = winner["spec"]["factor"]
    if factor == min(factors):
        spec["factor"] = factor * 0.3
    elif factor == max(factors):
        spec["factor"] = factor * 3
    else:
        return None, "interior_lr_and_no_late_gain"
    if (spec["factor"], spec["epochs"]) in seen:
        return None, "already_tested"
    return spec, "probe_lr_boundary"


def failure_kind(text):
    text = text.lower()
    if "proactive host memory guard" in text or "host_memory_pressure" in text:
        return "host_memory"
    if any(
        s in text
        for s in ("out of memory", "resourceexhausted", "cublas_status_alloc_failed")
    ):
        return "oom"
    if any(
        s in text
        for s in (
            "nan/inf",
            "loss không hữu hạn",
            "loss is nan",
            "invalid loss",
            "loss nan",
            "non-finite",
            "loss/val_loss nan",
        )
    ):
        return "nonfinite"
    if any(
        s in text
        for s in (
            "pytorchstreamreader",
            "badzipfile",
            "pickle data was truncated",
            "unexpected eof",
            "failed finding central directory",
        )
    ):
        return "checkpoint_corrupt"
    return "unexpected"


def run_trial(base, plan, name, spec, root, number, smoke=False):
    free = shutil.disk_usage(root).free / 1024**3
    if free < plan["minimum_project_free_gib"]:
        raise RuntimeError(
            f"Ổ lưu trial chỉ còn {free:.1f} GiB; cần {plan['minimum_project_free_gib']} GiB trước trial."
        )
    for attempt in range(plan["oom_retries"] + 1):
        cfg, run = trial_config(base, name, spec, root, number, attempt, smoke)
        config_file = run / "profile.json"
        run.mkdir(parents=True, exist_ok=True)
        if config_file.exists() and read_json(config_file) != cfg:
            raise ValueError("Trial profile đã đổi; không resume lẫn nhau")
        save_json(config_file, cfg)
        record_file = run / "result.json"
        with profile(config_file):
            if record_file.exists():
                old = read_json(record_file)
                if old["status"] == "complete":
                    validate_frozen(name)
                    assessment = read_json(directory(name) / "assessment.json")
                    if assessment["model"] != read_json(
                        directory(name) / "frozen.json"
                    ):
                        raise ValueError("Trial đã thay model")
                    return old
                if (
                    old["failure_kind"] == "oom"
                    or old["failure_kind"] == "checkpoint_corrupt"
                ):
                    continue
                if old["failure_kind"] == "nonfinite":
                    return old
            log = run / "console.log"
            try:
                if next(m for m in cfg["models"] if m["name"]==name)["family"]=="paddle" and attempt:
                    from .paddle_recovery import inherit_retry
                    from .data import rows
                    carried=inherit_retry(name,run,cfg,{task:len(rows("train",task)) for task in ("det","rec")})
                    if carried:print("CHECKPOINT_CARRIED",carried,flush=True)
                checked_run(
                    [
                        python_for("cct"),
                        "-u",
                        "-B",
                        "-m",
                        "ocr.adaptation.suite",
                        "run",
                        "--model",
                        name,
                    ],
                    log,
                )
                python = ROOT / ".venv-benchmark/Scripts/python.exe"
                checked_run(
                    [python, "-u", "-B", "-m", "ocr.adaptation.trial", "--model", name],
                    run / "val.log",
                )
                assessment = read_json(directory(name) / "assessment.json")
                record = {
                    "status": "complete",
                    "name": name,
                    "spec": spec,
                    "attempt": attempt,
                    "profile": str(config_file),
                    "folder": str(directory(name)),
                    "scores": assessment["scores"],
                    "curves": assessment["curves"],
                    "frozen_sha256": digest(directory(name) / "frozen.json"),
                    "smoke_only": smoke,
                }
                save_json(record_file, record)
                return record
            except RuntimeError:
                text = "\n".join(
                    p.read_text(encoding="utf-8", errors="replace")[-200000:]
                    for p in (log, run / "val.log")
                    if p.exists()
                )
                kind = failure_kind(text)
                record = {
                    "status": "failed",
                    "name": name,
                    "spec": spec,
                    "attempt": attempt,
                    "folder": str(directory(name)),
                    "profile": str(config_file),
                    "failure_kind": kind,
                    "log": str(log),
                    "smoke_only": smoke,
                }
                save_json(record_file, record)
                if (
                    kind in ("oom", "checkpoint_corrupt")
                    and attempt < plan["oom_retries"]
                ):
                    continue
                if kind in ("oom", "checkpoint_corrupt", "nonfinite"):
                    return record
                raise
    raise RuntimeError("Hết lượt phục hồi VRAM/checkpoint; xem result.json của trial")


def promote(name, winner, key, plan, trials):
    target = directory(name)
    if (target / "frozen.json").exists():
        previous = validate_frozen(name)
        if previous["details"].get("study_id") == key:
            return previous
        archive = (
            ROOT
            / "runs/ocr_vnlp/selection_history"
            / name
            / digest(target / "frozen.json")[:16]
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        if archive.exists():
            raise FileExistsError("Đã có bản lưu model cũ; không ghi đè")
        target.rename(archive)
    origin = Path(winner["folder"])
    with profile(winner["profile"]):
        selected = validate_frozen(name)
    (target / "onnx").mkdir(parents=True, exist_ok=True)
    for file, expected in selected["files"].items():
        source = origin / file
        dest = target / file
        if digest(source) != expected:
            raise ValueError("Artifact ứng viên đã thay đổi")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    result = freeze(
        name,
        {
            "study_id": key,
            "selected_trial": winner,
            "actual_training_config": selected["training_config"],
            "component_training_configs": selected["details"].get("component_training_configs"),
            "quality_checks": winner.get("quality_checks"),
            "architecture": selected["details"].get("architecture", name),
            "renamed_from": selected["details"].get("renamed_from"),
            "val_scores": winner["scores"],
            "selection_split": "val",
            "test_used_for_selection": False,
            "search_plan": plan,
            "trials_attempted": len(trials),
            "convergence": winner.get("component_convergence") or convergence(
                winner.get("curves", {}),
                winner["spec"]["epochs"],
                plan["late_best_fraction"],
            ),
            "claim": "best among tested valid configurations; not proven global optimum",
        },
    )
    save_json(target / "selection.json", result["details"])
    return result


def prune_native(trials, winner, root):
    deleted = []
    winner_folders = {Path(p).resolve() for p in
                      [winner["folder"], *winner.get("component_source_folders",[])]}
    for trial in trials:
        if trial.get("status") != "complete":
            continue
        folder = Path(trial["folder"]).resolve()
        if folder in winner_folders:
            continue
        if not folder.is_relative_to(root.resolve()) or folder.is_symlink():
            raise ValueError("Prune vượt thư mục study")
        for file in folder.rglob("*"):
            if (
                file.is_file()
                and "onnx" not in file.relative_to(folder).parts
                and file.suffix
                in (".pth", ".keras", ".pdparams", ".pdopt", ".pdstates")
            ):
                if file.is_symlink():
                    raise ValueError("Không prune symlink")
                deleted.append(str(file))
                file.unlink()
    return deleted


def optimize_model(name):
    base, plan, key, root = study()
    model_plan = plan["models"][name]
    model_dir = root / name
    model_dir.mkdir(parents=True, exist_ok=True)
    with model_lock(ROOT / "runs/ocr_vnlp/automation"):
        if (directory(name) / "frozen.json").exists():
            frozen = validate_frozen(name)
            if frozen["details"].get("study_id") == key:
                print(name, "đã chọn theo cùng study; dùng lại.", flush=True)
                return frozen
        smoke_spec = {**model_plan, "factor": model_plan["lr_factors"][1], "epochs": 1}
        smoke = run_trial(base, plan, name, smoke_spec, root, "smoke", True)
        if smoke["status"] != "complete":
            raise RuntimeError(f"Smoke {name} chưa đạt; không train dài.")
        baseline = None
        quality_paddle = bool(base.get("quality_policy")) and next(m for m in base["models"] if m["name"]==name)["family"]=="paddle"
        if quality_paddle:
            from .quality import prepare_baseline
            baseline = prepare_baseline(base,plan,name,root)
        trials = []
        for index, factor in enumerate(model_plan["lr_factors"]):
            spec = {**model_plan, "factor": factor}
            trial = run_trial(base, plan, name, spec, root, f"initial_{index + 1}")
            trials.append(trial)
            save_json(model_dir / "trials.json", trials)
        for index in range(plan["adaptive_trials_per_model"]):
            winner = best_trial(trials)
            spec, reason = adaptive_spec(winner, trials, model_plan, plan)
            if spec is None:
                break
            print(name, "AUTO:", reason, spec, flush=True)
            trial = run_trial(base, plan, name, spec, root, f"adaptive_{index + 1}")
            trial["adaptive_reason"] = reason
            trials.append(trial)
            save_json(model_dir / "trials.json", trials)
        winner = best_trial(trials)
        if quality_paddle:
            from .quality import select_paddle
            winner = select_paddle(name,trials,baseline,root,plan)
        elif base.get("quality_policy") and name=="LPRNet_VN":
            from .quality import policy
            winner["quality_checks"]={"status":"passed","selection_split":"val","test_used":False,
                "preprocessing": "image_only_rows_v1", "finite_validation_required":True,
                "ctc_feasibility_required":True,"initialization":"random",
                "minimum_epoch_fraction":policy()["lprnet"]["minimum_epoch_fraction"],
                "trained_trials":len(trials),"claim":"best among bounded valid trials"}
        result = promote(name, winner, key, plan, trials)
        if plan["prune_nonwinner_native_checkpoints"]:
            save_json(
                model_dir / "pruned_native.json",
                {
                    "files": prune_native(trials, winner, root),
                    "winner_preserved": winner["folder"],
                },
            )
        print(
            name,
            "SELECTED:",
            winner["scores"],
            result["details"]["convergence"],
            flush=True,
        )
        return result


def finalized():
    _, _, key, _ = study()
    models = {m["name"]: validate_frozen(m["name"]) for m in settings()["models"]}
    if any(
        m["smoke_only"] or m["details"].get("study_id") != key for m in models.values()
    ):
        raise ValueError(
            "Chưa chọn đủ bảy model theo cùng study; chạy hết notebook09 trước."
        )
    from .quality import verify_quality
    verify_quality(models)
    return {
        "study_id": key,
        "models": models,
        "selection_split": "val",
        "test_used": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        save_json(directory() / "selection_complete.json", finalized())
        print("Đã chốt đủ bảy FP32 bằng val, sẵn sàng notebook10/11.", flush=True)
    elif args.model:
        optimize_model(args.model)
    else:
        parser.error("Cần --model hoặc --finalize")
