"""Lượng tử VietLPR mới: calibration train, chọn val, đo test sau khi đóng băng."""

import argparse
from collections import Counter
import csv
import gc
import math
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys

import cv2
import numpy as np
import onnx

from ocr import cpu_protocol as cpu
from ocr.config import ROOT, save_json
from ocr.data import image, split_signature
from ocr.metrics import text_scores
from ocr.paddle_suite_state import model_lock
from .common import (
    settings,
    directory,
    read_json,
    digest,
    code_signature,
    validate_frozen,
)
from .data import rows, verify_dataset
from .measurement import measure_pass
from .runtime import pipeline_from_directory
from .benchmark import environment, power, check_power, now
from .search import PLAN, signature, finalized

NAME = "VietLPR_v1"
VARIANTS = ("fp32", "int8", "int4")


def artifacts(folder):
    return {
        p.name: digest(p) for p in sorted((folder / "onnx").glob("*")) if p.is_file()
    }


def graph_info(path):
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    ops = dict(Counter(n.op_type for n in model.graph.node))
    quantized = any(
        ops.get(k, 0)
        for k in ("QuantizeLinear", "DequantizeLinear", "MatMulNBits", "MatMulInteger")
    )
    floating = sum(ops.get(k, 0) for k in ("Conv", "MatMul", "Gemm"))
    return {"ops": ops, "quantized": quantized, "floating_compute_nodes": floating}


def make_int8(source, output, samples, spec):
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
        quantize_dynamic,
    )

    if spec["method"] == "dynamic":
        quantize_dynamic(
            str(source),
            str(output),
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
            extra_options={"MatMulConstBOnly": True},
        )
        return

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.values = (x[i : i + 1] for x in samples for i in range(x.shape[0]))

        def get_next(self):
            value = next(self.values, None)
            return None if value is None else {"input": value}

    dtype = {"s8": QuantType.QInt8, "u8": QuantType.QUInt8}
    quantize_static(
        str(source),
        str(output),
        Reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=dtype[spec["activation"]],
        weight_type=dtype[spec["weight"]],
        per_channel=True,
        op_types_to_quantize=spec["ops"],
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={
            "ActivationSymmetric": spec["activation"] == "s8",
            "WeightSymmetric": spec["weight"] == "s8",
            "DedicatedQDQPair": True,
        },
    )


def make_int4(source, output, block):
    from onnxruntime.quantization.matmul_4bits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMul4BitsQuantizer,
    )

    cfg = DefaultWeightOnlyQuantConfig(
        block_size=block,
        is_symmetric=True,
        accuracy_level=0,
        op_types_to_quantize=("MatMul",),
    )
    q = MatMul4BitsQuantizer(onnx.load(str(source)), algo_config=cfg)
    q.process()
    q.model.save_model_to_file(str(output), use_external_data_format=False)


def calibration(plan):
    from third_party.VietLPR_v2.inference import LPR

    base = directory(NAME) / "onnx"
    native = LPR(
        str(base / "det.onnx"),
        str(base / "rec.onnx"),
        str(base / "lpr_config.json"),
        threads=4,
    )

    def choose(branch, count, seed):
        values = rows("train", branch)
        ids = list(range(len(values)))
        random.Random(seed).shuffle(ids)
        return [values[i] for i in ids[:count]]

    det_rows = choose("det", plan["calibration_det_train"], settings()["seed"])
    rec_rows = choose("rec", plan["calibration_rec_train"], settings()["seed"] + 1)
    tensor = lambda x: (
        np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32) * (1 / 255.0)
    )
    tensors = {"det": [], "rec": []}
    for row in det_rows:
        pixels = image(row["path"])
        tensors["det"].append(
            tensor(
                cv2.resize(pixels, (native.S, native.S), interpolation=cv2.INTER_LINEAR)
            )
        )
        for quad, _ in native.detect(pixels):
            tensors["rec"].append(tensor(native.crop(pixels, quad)))
    for row in rec_rows:
        pixels = image(row["path"])
        h, w = pixels.shape[:2]
        tensors["rec"].append(
            tensor(native.crop(pixels, np.float32([[0, 0], [w, 0], [w, h], [0, h]])))
        )
    recipe = {
        "split": "train",
        "det_signature": split_signature(det_rows),
        "rec_signature": split_signature(rec_rows),
        "det_samples": len(tensors["det"]),
        "rec_samples": len(tensors["rec"]),
        "rec_source": "FP32 predicted train DET crops + existing train REC crops",
        "test_used": False,
    }
    if not all(tensors.values()):
        raise ValueError("Không đủ calibration train")
    return tensors, recipe


def gate(scores, baseline, plan):
    return (
        scores["ACC"] >= baseline["ACC"] - plan["maximum_acc_loss_pp"]
        and scores["CER"] <= baseline["CER"] + plan["maximum_cer_increase_pp"]
    )


def choose_candidate(trials, baseline, plan):
    eligible = [t for t in trials if gate(t["scores"], baseline, plan)]
    if not trials:
        raise RuntimeError(
            "Không có graph lượng tử hợp lệ; không thay FP32 rồi gắn nhãn INT8/INT4."
        )
    chosen = (
        min(eligible, key=lambda t: t["Speed"])
        if eligible
        else max(
            trials, key=lambda t: (t["scores"]["ACC"], -t["scores"]["CER"], -t["Speed"])
        )
    )
    return {
        **chosen,
        "quality_gate": bool(eligible),
        "selection_split": "val",
        "test_used": False,
    }


def val_assess(folder, plan, pixels, references, warm):
    infer = pipeline_from_directory(folder, settings()["benchmark"]["threads"])
    means = []
    expected = None
    for index in range(plan["val_rounds"]):
        predicted, times, _ = measure_pass(
            infer, pixels, warm, settings()["benchmark"], settings()["seed"] + index
        )
        if expected is not None and predicted != expected:
            raise ValueError("Dự đoán val thay đổi giữa vòng")
        expected = predicted
        means.append(statistics.mean(times))
    del infer
    gc.collect()
    return {
        "scores": text_scores(expected, references),
        "Speed": statistics.mean(means),
        "round_mean_ms": means,
    }


def identity():
    return {
        "source": validate_frozen(NAME),
        "code_signature": code_signature(),
        "settings": settings(),
        "environment": environment(),
        "cpu_protocol": cpu.apply(),
        "power": power(),
        "plan": read_json(PLAN)["quantization"],
    }


def safe_folder(path):
    folder = Path(path).resolve()
    if not folder.is_relative_to((directory() / "quantization").resolve()):
        raise ValueError("Sai thư mục quantization")
    return folder


def prepare():
    from onnxruntime.quantization.shape_inference import quant_pre_process

    finalized()
    verify_dataset()
    context = cpu.apply()
    cv2.setNumThreads(1)
    contract = identity()
    plan = contract["plan"]
    key = signature(contract)[:16]
    root = directory() / "quantization" / key
    root.mkdir(parents=True, exist_ok=True)
    if (root / "prepared.json").exists():
        saved = read_json(root / "prepared.json")
        validate_prepared(root, saved)
        return root, saved
    val = rows("val")
    pixels = [image(r["path"]) for r in val]
    references = [r["text"] for r in val]
    warm = pixels[0]
    expected_power = power()
    check_power(expected_power)
    original = directory(NAME) / "onnx"

    def copy_source(folder):
        (folder / "onnx").mkdir(parents=True, exist_ok=True)
        for p in original.glob("*"):
            if p.is_file():
                shutil.copy2(p, folder / "onnx" / p.name)

    fp32 = root / "fp32"
    copy_source(fp32)
    if artifacts(fp32) != artifacts(directory(NAME)):
        raise ValueError("FP32 sao chép sai")
    baseline = val_assess(fp32, plan, pixels, references, warm)
    source_scores = contract["source"]["details"]["val_scores"]
    if any(
        abs(baseline["scores"][k] - source_scores[k]) > 1e-9 for k in ("ACC", "CER")
    ):
        raise ValueError("FP32 val khác model đã chốt ở notebook09")
    tensors, recipe = calibration(plan)
    save_json(root / "calibration.json", recipe)
    pre = root / "preprocessed"
    pre.mkdir(exist_ok=True)
    for task in ("det", "rec"):
        quant_pre_process(
            original / f"{task}.onnx",
            pre / f"{task}.onnx",
            skip_optimization=True,
            auto_merge=True,
        )
    selected = {
        "fp32": {
            **baseline,
            "label": NAME + "_FP32",
            "quality_gate": True,
            "artifacts": artifacts(fp32),
        }
    }
    for precision, specs in (
        ("int8", plan["int8_candidates"]),
        (
            "int4",
            [
                {"name": f"block_{b}", "block": b, "tasks": ["rec"]}
                for b in plan["int4_blocks"]
            ],
        ),
    ):
        trials = []
        for spec in specs:
            folder = root / "candidates" / f"{precision}_{spec['name']}"
            record = folder / "candidate.json"
            if record.exists():
                old = read_json(record)
                if old["contract"] != contract:
                    raise ValueError("Ứng viên khác nguồn/code/máy")
                if old.get("status") == "complete":
                    if old["artifacts"] != artifacts(folder):
                        raise ValueError("Graph ứng viên đã đổi")
                    trials.append(old)
                    continue
            copy_source(folder)
            for task in spec["tasks"]:
                output = folder / "onnx" / f"{task}.onnx"
                if precision == "int8":
                    make_int8(pre / f"{task}.onnx", output, tensors[task], spec)
                else:
                    make_int4(original / f"{task}.onnx", output, spec["block"])
            graphs = {
                t: graph_info(folder / "onnx" / f"{t}.onnx") for t in ("det", "rec")
            }
            if not any(g["quantized"] for g in graphs.values()):
                raise ValueError("Graph chưa lượng tử hóa thực")
            measured = val_assess(folder, plan, pixels, references, warm)
            cpu.check(context)
            check_power(expected_power)
            trial = {
                **measured,
                "status": "complete",
                "contract": contract,
                "spec": spec,
                "graphs": graphs,
                "folder": str(folder),
                "artifacts": artifacts(folder),
            }
            save_json(record, trial)
            trials.append(trial)
            print(precision, spec["name"], "VAL:", measured, flush=True)
        chosen = choose_candidate(trials, baseline["scores"], plan)
        dest = root / precision
        copy_source(dest)
        for t in ("det", "rec"):
            shutil.copy2(
                Path(chosen["folder"]) / "onnx" / f"{t}.onnx",
                dest / "onnx" / f"{t}.onnx",
            )
        mixed = any(g["floating_compute_nodes"] for g in chosen["graphs"].values())
        selected[precision] = {
            **chosen,
            "label": NAME + "_" + precision.upper() + ("_mixed" if mixed else ""),
            "artifacts": artifacts(dest),
            "trials": trials,
        }
    cpu.check(context)
    check_power(expected_power)
    saved = {
        "contract": contract,
        "models": selected,
        "val_signature": split_signature(val),
        "calibration": recipe,
        "selection_split": "val",
        "test_used_for_selection": False,
    }
    save_json(root / "prepared.json", saved)
    return root, saved


def validate_prepared(root, saved):
    if saved["contract"] != identity():
        raise ValueError("Model/code/môi trường đã đổi; không trộn kết quả")
    if saved["val_signature"] != split_signature(rows("val")):
        raise ValueError("Val đã đổi")
    for name in VARIANTS:
        if saved["models"][name]["artifacts"] != artifacts(root / name):
            raise ValueError("Graph đã đóng băng bị đổi")


def test_manifest(root, saved):
    path = root / "test_manifest.json"
    if path.exists():
        m = read_json(path)
    else:
        orders = []
        for i in range(settings()["benchmark"]["rounds"]):
            order = list(VARIANTS)
            random.Random(settings()["seed"] + i).shuffle(order)
            orders.append(order)
        m = {
            "prepared_sha256": digest(root / "prepared.json"),
            "cpu_protocol": cpu.apply(),
            "power": power(),
            "environment": environment(),
            "orders": orders,
            "test_signature": split_signature(rows("test")),
            "created_utc": now(),
            "scope": settings()["benchmark"]["scope"],
            "disk_io_in_timed_loop": False,
            "measurement": "ocr.adaptation.measurement.measure_pass; same as notebook10",
        }
        save_json(path, m)
    if (
        m["prepared_sha256"] != digest(root / "prepared.json")
        or m["environment"] != environment()
    ):
        raise ValueError("Lượt test khác model/máy")
    if m["test_signature"] != split_signature(rows("test")):
        raise ValueError("Test đã đổi")
    cpu.apply(m["cpu_protocol"])
    check_power(m["power"])
    return m


def check_record(record, m, saved, name, index, test):
    if (
        record["variant"] != name
        or record["round"] != index
        or record["model"] != saved["models"][name]["artifacts"]
        or record["manifest"] != signature(m)
        or record["cpu_protocol"] != m["cpu_protocol"]
        or record["before"]["power"] != m["power"]
        or record["after"]["power"] != m["power"]
    ):
        raise ValueError("Pass khác nguồn/model/CPU/nguồn điện")
    if [(d["image"], d["GT"]) for d in record["details"]] != [
        (r["relative"], r["text"]) for r in test
    ]:
        raise ValueError("Pass khác test")
    if any(
        not math.isfinite(d["time_ms"]) or d["time_ms"] <= 0 for d in record["details"]
    ):
        raise ValueError("Speed không hợp lệ")


def worker(root, name, index):
    saved = read_json(root / "prepared.json")
    validate_prepared(root, saved)
    m = test_manifest(root, saved)
    cv2.setNumThreads(settings()["benchmark"]["opencv_threads"])
    test = rows("test")
    val = rows("val")
    path = root / "passes" / name / f"round_{index + 1:02d}.json"
    if path.exists():
        check_record(read_json(path), m, saved, name, index, test)
        return
    pixels = [image(r["path"]) for r in test]
    warm = image(val[0]["path"])
    infer = pipeline_from_directory(root / name, settings()["benchmark"]["threads"])

    def snapshot():
        import psutil

        return {
            "utc": now(),
            "cpu_percent": psutil.cpu_percent(interval=1),
            "power": check_power(m["power"]),
        }

    predicted, times, before = measure_pass(
        infer,
        pixels,
        warm,
        settings()["benchmark"],
        settings()["seed"] + index,
        snapshot,
    )
    cpu.check(m["cpu_protocol"])
    record = {
        "variant": name,
        "round": index,
        "model": saved["models"][name]["artifacts"],
        "manifest": signature(m),
        "cpu_protocol": m["cpu_protocol"],
        "before": before,
        "after": {"utc": now(), "power": check_power(m["power"])},
        "details": [
            {"image": r["relative"], "GT": r["text"], "prediction": p, "time_ms": t}
            for r, p, t in zip(test, predicted, times)
        ],
    }
    check_record(record, m, saved, name, index, test)
    save_json(path, record)
    print(
        name,
        f"{index + 1}/{settings()['benchmark']['rounds']}",
        statistics.mean(times),
        "ms/image",
        flush=True,
    )


def render(results):
    slow = max(r["Speed"] for r in results)
    table = "| Rank | Model | ACC (%) ↑ | CER (%) ↓ | Speed ± SD (ms/image) ↓ | FPS ↑ | Speedup (×) ↑ | Size (MB) ↓ | Val gate |\n|---:|---|---:|---:|---:|---:|---:|---:|---|"
    for rank, r in enumerate(sorted(results, key=lambda r: -r["FPS"]), 1):
        table += f"\n| {rank} | {r['Model']} | {r['ACC']:.2f} | {r['CER']:.2f} | {r['Speed']:.2f} ± {r['Speed_std']:.2f} | {r['FPS']:.2f} | {slow / r['Speed']:.2f} | {r['Size_MB']:.2f} | {'PASS' if r['quality_gate'] else 'FAIL'} |"
    return table


def collect(root, saved, m):
    test = rows("test")
    results = []
    for name in VARIANTS:
        records = [
            read_json(root / "passes" / name / f"round_{i + 1:02d}.json")
            for i in range(settings()["benchmark"]["rounds"])
        ]
        for i, r in enumerate(records):
            check_record(r, m, saved, name, i, test)
        pred = [d["prediction"] for d in records[0]["details"]]
        if any([d["prediction"] for d in r["details"]] != pred for r in records[1:]):
            raise ValueError("Dự đoán test thay đổi giữa vòng")
        means = [statistics.mean(d["time_ms"] for d in r["details"]) for r in records]
        mean = statistics.mean(means)
        results.append(
            {
                "Model": saved["models"][name]["label"],
                **text_scores(pred, [r["text"] for r in test]),
                "Speed": mean,
                "Speed_std": statistics.stdev(means),
                "FPS": 1000 / mean,
                "round_mean_ms": means,
                "Size_MB": sum(
                    (root / name / "onnx" / f"{t}.onnx").stat().st_size
                    for t in ("det", "rec")
                )
                / 1e6,
                "quality_gate": saved["models"][name]["quality_gate"],
            }
        )
    return results


def run():
    with (
        model_lock(directory() / "automation"),
        model_lock(directory() / "quantization"),
    ):
        root, saved = prepare()
        m = test_manifest(root, saved)
        completed = 0
        try:
            for index, order in enumerate(m["orders"]):
                for name in order:
                    save_json(
                        root / "state.json",
                        {
                            "status": "running",
                            "variant": name,
                            "round": index + 1,
                            "completed_passes": completed,
                            "total_passes": 15,
                        },
                    )
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-B",
                            "-m",
                            "ocr.adaptation.quantize",
                            "worker",
                            "--run-dir",
                            str(root),
                            "--variant",
                            name,
                            "--round",
                            str(index),
                        ],
                        cwd=ROOT,
                        check=True,
                    )
                    completed += 1
            validate_prepared(root, saved)
            result = collect(root, saved, m)
            save_json(root / "results.json", result)
            (root / "comparison.md").write_text(render(result) + "\n", encoding="utf-8")
            with (root / "comparison.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=[k for k in result[0] if k != "round_mean_ms"]
                )
                writer.writeheader()
                writer.writerows(
                    {k: v for k, v in r.items() if k != "round_mean_ms"} for r in result
                )
            save_json(
                root / "state.json",
                {
                    "status": "complete",
                    "completed_passes": completed,
                    "total_passes": 15,
                },
            )
            save_json(directory() / "quantization/latest.json", {"run_dir": str(root)})
            print(render(result), flush=True)
        except BaseException as error:
            save_json(
                root / "state.json",
                {
                    "status": "interrupted",
                    "completed_passes": completed,
                    "error": str(error),
                },
            )
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "worker"))
    p.add_argument("--run-dir")
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--round", type=int)
    a = p.parse_args()
    if a.action == "run":
        run()
    else:
        worker(safe_folder(a.run_dir), a.variant, a.round)
