"""Fine-tune DET/REC bằng vòng train PaddleOCR gốc."""

import math
import os
import re
import shutil
import subprocess
import sys

import yaml

from ocr.config import ROOT, save_json
from .common import (
    settings,
    training_for,
    prepared_directory,
    entry,
    directory,
    read_json,
    digest,
    freeze,
)
from .sources import checkout, asset
from .data import rows


def native_eval_resize(config):
    op=next(t["DetResizeForTest"] for t in config["Eval"]["dataset"]["transforms"]
            if "DetResizeForTest" in t) or {}
    return {"limit_side_len":736,"limit_type":"min","max_side_limit":4000,**op}


def config_for(name, task, source):
    cfg, model = settings(), entry(name)
    path = source / f"configs/{task}/{model['version']}/{name}_{task}.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    run = directory(name) / task
    training = training_for(name)
    batch = training["det_batch" if task == "det" else "rec_batch"]
    global_ = config["Global"]
    global_.update(
        use_gpu=True,
        epoch_num=training["epochs"],
        distributed=False,
        use_amp=False,
        print_batch_step=20,
        seed=cfg["seed"],
        save_model_dir=str(run),
        save_epoch_step=training["epochs"],
        pretrained_model=str(asset(f"{name}_{task}_pretrained.pdparams")),
        checkpoints=None,
        eval_batch_step=[0, max(1, math.ceil(len(rows("train", task)) / batch))],
        eval_batch_epoch=None if cfg.get("smoke_limit") else 1,
        use_visualdl=False,
    )
    lr = config["Optimizer"]["lr"]
    lr["learning_rate"] = (
        lr["learning_rate"] * training["paddle_lr_scale"]
        if "paddle_lr_scale" in training
        else training["lr"]
    )
    if cfg.get("smoke_limit"):
        lr["warmup_epoch"] = 0
        global_["eval_batch_step"] = [0, 1]
    for split, key in (("train", "Train"), ("val", "Eval")):
        data = config[key]["dataset"]
        data["data_dir"] = str(ROOT)
        data["label_file_list"] = [str(prepared_directory() / f"{split}_{task}.txt")]
        loader = config[key]["loader"]
        loader.update(
            num_workers=0,
            batch_size_per_card=batch if split == "train" else 1,
            drop_last=False,
        )
        if "sampler" in config[key]:
            config[key]["sampler"]["first_bs"] = batch
        for op in data["transforms"]:
            # Không lật ngang chữ; giữ các augment còn lại của cấu hình nguồn.
            if op.get("IaaAugment"):
                op["IaaAugment"]["augmenter_args"] = [
                    a
                    for a in op["IaaAugment"]["augmenter_args"]
                    if a["type"] != "Fliplr"
                ]
            for value in op.values():
                if isinstance(value, dict) and "total_epoch" in value:
                    value["total_epoch"] = training["epochs"]
    # Dùng nguyên dictionary nguồn để nạp được head pretrained, không đổi số lớp.
    if global_.get("character_dict_path"):
        global_["character_dict_path"] = str(source / global_["character_dict_path"])
    target = directory(name) / f"{task}.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    if (
        target.is_file()
        and yaml.safe_load(target.read_text(encoding="utf-8")) != config
    ):
        raise ValueError("Config đã đổi; không resume lên lượt khác cấu hình")
    target.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return target, config


def execute(command, source, log=None, allowed_returncodes=()):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "FLAGS_enable_pir_api": "1"}
    if log is None:
        return subprocess.run(
            [str(x) for x in command], cwd=source, check=True, env=env
        )
    log.parent.mkdir(parents=True, exist_ok=True)
    with (
        log.open("a", encoding="utf-8") as stream,
        subprocess.Popen(
            [str(x) for x in command],
            cwd=source,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process,
    ):
        for line in process.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
            if re.search(r"\b\w*loss\w*\s*:\s*(?:nan|[+-]?inf)\b", line, re.IGNORECASE):
                process.kill()
                process.wait()
                raise RuntimeError(
                    "Paddle loss NaN/Inf; loại trial, không xuất model lỗi"
                )
        code=process.wait()
        if code and code not in allowed_returncodes:
            raise RuntimeError(f"Paddle train lỗi; xem {log}")
        return code


def train(name):
    # The worker and the existing preflight own CUDA. Keeping a second Paddle
    # context in this waiting parent needlessly consumes RAM/commit and VRAM.
    from .paddle_recovery import checkpoint_epoch
    source = checkout("paddle")
    for task in ("det", "rec"):
        path, config = config_for(name, task, source)
        run = directory(name) / task
        complete = run / "completed.json"
        if complete.is_file():
            if read_json(complete)["config_sha256"] != digest(path):
                raise ValueError("Config khác lượt đã train")
            continue
        # Wrapper restores the saved step counter and enforces host-memory safety;
        # the pinned PaddleOCR source remains untouched.
        cmd = [sys.executable, "-u", ROOT / "scripts/paddle_training_worker.py",
               "--upstream", source / "tools/train.py", "-c", path]
        stalled=0
        while checkpoint_epoch(run)<config["Global"]["epoch_num"]:
            before=checkpoint_epoch(run)
            current=list(cmd)
            if before:current += ["-o", f"Global.checkpoints={run / 'latest'}"]
            code=execute(current,source,run/"train_console.log",allowed_returncodes=(86,88))
            after=checkpoint_epoch(run)
            if code==88 and after<=before:
                raise RuntimeError("Epoch recycling did not save a newer checkpoint")
            if code==0 and after<config["Global"]["epoch_num"]:
                raise RuntimeError("Native trainer exited before its epoch budget")
            if code==86:
                stalled=stalled+1 if after<=before else 0
                if stalled>=3:
                    raise RuntimeError("HOST_MEMORY_PRESSURE: repeated guard stops without checkpoint progress; batch unchanged")
                print(f"HOST_MEMORY_RECOVERY: release worker, resume epoch {after+1}; batch unchanged",flush=True)
            else:stalled=0
            if after<config["Global"]["epoch_num"]:
                print(f"EPOCH_RECYCLE: checkpoint {after} saved; continue epoch {after+1} with the same optimizer and batch",flush=True)
        if not (run / "best_accuracy.pdparams").is_file():
            raise FileNotFoundError("Train chưa tạo best trên val")
        save_json(
            complete,
            {
                "config_sha256": digest(path),
                "selection_split": "val",
                "checkpoint": "best_accuracy",
                "epochs_budget": config["Global"]["epoch_num"],
                "optimizer_lr": config["Optimizer"]["lr"]["learning_rate"],
            },
        )


def export(name):
    import numpy as np
    import onnxruntime as ort
    import paddle.inference as inference
    from ocr.data import image
    from ocr.paddle_suite_runtime import Preprocessor

    source = checkout("paddle")
    base = directory(name)
    (base / "onnx").mkdir(exist_ok=True)
    for task in ("det", "rec"):
        checkpoint = base / task / "best_accuracy"
        if not checkpoint.with_suffix(".pdparams").is_file():
            raise FileNotFoundError(checkpoint)
        target = base / "source" / task
        execute(
            [
                sys.executable,
                source / "tools/export_model.py",
                "-c",
                base / f"{task}.yml",
                "-o",
                f"Global.pretrained_model={checkpoint}",
                f"Global.save_inference_dir={target}",
                "Global.use_gpu=False",
            ],
            source,
        )
        graphs = list(target.glob("*.json")) + list(target.glob("*.pdmodel"))
        if len(graphs) != 1:
            raise ValueError("Không xác định được graph Paddle đã xuất")
        params = target / "inference.pdiparams"
        execute(
            [
                sys.executable,
                "-m",
                "paddle2onnx.command",
                "--model_dir",
                target,
                "--model_filename",
                graphs[0].name,
                "--params_filename",
                params.name,
                "--save_file",
                base / "onnx" / f"{task}.onnx",
                "--opset_version",
                "17",
            ],
            source,
        )
    resize = {"limit_side_len": 960, "limit_type": "max", "max_side_limit": 4000}
    if settings().get("quality_policy"):
        evaluation = yaml.safe_load((base/"det.yml").read_text(encoding="utf-8"))
        resize = native_eval_resize(evaluation)
    pre = Preprocessor(base, resize)
    checks = []
    for task in ("det", "rec"):
        target = base / "source" / task
        graph = next(iter([*target.glob("*.json"), *target.glob("*.pdmodel")]))
        config = inference.Config(str(graph), str(target / "inference.pdiparams"))
        config.disable_gpu()
        config.disable_mkldnn()
        config.set_cpu_math_library_num_threads(4)
        predictor = inference.create_predictor(config)
        engine = ort.InferenceSession(
            str(base / "onnx" / f"{task}.onnx"), providers=["CPUExecutionProvider"]
        )
        for row in rows("val", task)[:3]:
            pixels = image(row["path"])
            data = pre.det_input(pixels)[0] if task == "det" else pre.rec_input(pixels)
            handle = predictor.get_input_handle(predictor.get_input_names()[0])
            handle.reshape(data.shape)
            handle.copy_from_cpu(data)
            predictor.run()
            reference = predictor.get_output_handle(
                predictor.get_output_names()[0]
            ).copy_to_cpu()
            actual = engine.run(None, {engine.get_inputs()[0].name: data})[0]
            np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4)
            checks.append(
                {
                    "task": task,
                    "image": row["relative"],
                    "max_abs": float(np.max(np.abs(actual - reference))),
                }
            )
        # YAML suy luận cũng nằm trong bộ checksum portable.
        shutil.copy2(target / "inference.yml", base / "onnx" / f"{task}.yml")
    save_json(base / "onnx/runtime.json", {"family": "paddle", "resize": resize})
    return freeze(
        name,
        {
            "conversion_checks": checks,
            "source_commit": settings()["sources"]["paddle"]["revision"],
            "initialization": "official pretrained DET/REC; original dictionaries",
            "best": "native val hmean/acc",
            "training_execution": {
                task: read_json(base / task / "execution.json")
                for task in ("det", "rec") if (base / task / "execution.json").is_file()
            },
            "resume_transition": read_json(base / "optimization_transition.json")
                if (base / "optimization_transition.json").is_file() else None,
        },
    )


def export_epoch_zero(name):
    """Export official initialization with the same source config and parity gate."""
    source=checkout("paddle")
    base=directory(name)
    for task in ("det","rec"):
        config_for(name,task,source)
        folder=base/task
        folder.mkdir(parents=True,exist_ok=True)
        shutil.copy2(asset(f"{name}_{task}_pretrained.pdparams"),folder/"best_accuracy.pdparams")
    result=export(name)
    result["details"].update(epochs_trained=0,weights_retrained=False,baseline="official pretrained epoch0")
    save_json(base/"frozen.json",result)
    return result
