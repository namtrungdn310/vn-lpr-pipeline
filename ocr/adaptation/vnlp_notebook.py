"""Điều phối Run All 09–11, framework chạy bằng tiến trình con riêng."""

import os
from functools import wraps
from pathlib import Path

from ocr.config import ROOT
from .common import settings, directory, read_json
from .notebook import run
from .suite import python_for

PROFILE = ROOT / "configs/ocr/vnlp_training.json"


def with_profile(function):
    """Chỉ đổi profile trong lời gọi; không làm notebook lịch sử dùng nhầm."""

    @wraps(function)
    def scoped(*args, **kwargs):
        previous = os.environ.get("VN_LPR_OCR_CONFIG")
        os.environ["VN_LPR_OCR_CONFIG"] = str(PROFILE)
        try:
            return function(*args, **kwargs)
        finally:
            if previous is None:
                os.environ.pop("VN_LPR_OCR_CONFIG", None)
            else:
                os.environ["VN_LPR_OCR_CONFIG"] = previous

    return scoped


@with_profile
def select_profile():
    return settings()


@with_profile
def overview():
    cfg = select_profile()
    manifest = read_json(ROOT / cfg["dataset_manifest"])
    if manifest["content_fingerprint"] != cfg["dataset_fingerprint"]:
        raise ValueError("VNLP khác fingerprint đã chốt; không chạy train")
    if manifest["label_statistics"]["maximum_plate_length"] > 9:
        raise ValueError(
            "CCT/LPRNet đang dùng tối đa chín ký tự; cần sửa head, không cắt nhãn"
        )
    return {
        "profile": str(PROFILE),
        "dataset": cfg["dataset"],
        "fingerprint": cfg["dataset_fingerprint"],
        "splits": manifest["split_summary"],
        "models": cfg["models"],
        "output": str(directory()),
        "checks": "Mới đọc manifest; suite kiểm toàn bộ checksum trước train/benchmark.",
    }


@with_profile
def prepare():
    select_profile()
    return run(python_for("cct"), "-m", "ocr.adaptation.suite", "prepare")


@with_profile
def train_model(name):
    select_profile()
    return run(python_for("cct"), "-m", "ocr.adaptation.search", "--model", name)


@with_profile
def bootstrap(training=True):
    from .pc_setup import ensure_environments, ensure_dataset, guard

    print(guard(gpu=training), flush=True)
    print(ensure_dataset(settings()), flush=True)
    print(ensure_environments(training), flush=True)
    return overview()


@with_profile
def finalize():
    return run(python_for("cct"), "-m", "ocr.adaptation.search", "--finalize")


@with_profile
def selection_table():
    table = "| Model | Val ACC (%) | Val CER (%) | Trials | Convergence |\n|---|---:|---:|---:|---|"
    for m in settings()["models"]:
        path = directory(m["name"]) / "selection.json"
        if not path.exists():
            raise ValueError("Chưa đủ model; chạy hết notebook09.")
        s = read_json(path)
        v = s["val_scores"]
        table += f"\n| {m['name']} | {v['ACC']:.2f} | {v['CER']:.2f} | {s['trials_attempted']} | {s['convergence']} |"
    return table


@with_profile
def quantize():
    return run(
        ROOT / ".venv-benchmark/Scripts/python.exe",
        "-m",
        "ocr.adaptation.quantize",
        "run",
    )


@with_profile
def quantization_table():
    path = directory() / "quantization/latest.json"
    if not path.is_file():
        raise ValueError("Chưa hoàn tất notebook11.")
    folder = directory() / "quantization" / Path(read_json(path)["run_dir"]).name
    return (folder / "comparison.md").read_text(encoding="utf-8")


@with_profile
def benchmark(resume=True):
    select_profile()
    python = ROOT / ".venv-benchmark/Scripts/python.exe"
    if not python.is_file():
        raise FileNotFoundError(
            "Chưa có .venv-benchmark trên PC; xem scripts/setup_pc.ps1"
        )
    arguments = ["-m", "ocr.adaptation.benchmark", "run"]
    active = directory() / "active_benchmark.json"
    if resume and active.is_file():
        arguments += ["--run-dir", read_json(active)["run_dir"]]
    return run(python, *arguments)


@with_profile
def comparison():
    select_profile()
    pointer = directory() / "latest_benchmark.json"
    if not pointer.is_file():
        return "Chưa có benchmark VNLP. Bảng chỉ xuất hiện sau khi đủ bảy model và năm vòng."
    # Pointer của PC có thể dùng ổ đĩa khác; thư mục lượt đo giữ cùng tên.
    folder = (
        directory() / "benchmark" / Path(read_json(pointer)["run_dir"]).name
    ).resolve()
    if not folder.is_relative_to((directory() / "benchmark").resolve()):
        raise ValueError("Kết quả nằm ngoài lượt VNLP")
    manifest = read_json(folder / "manifest.json")
    if (
        manifest["settings"] != settings()
        or read_json(folder / "state.json")["status"] != "complete"
    ):
        raise ValueError("Kết quả chưa hoàn tất hoặc khác profile VNLP")
    # Hiển thị bản bảng đã chốt, cho phép đọc trên laptop sau khi chuyển từ PC.
    return (folder / "comparison.md").read_text(encoding="utf-8")
