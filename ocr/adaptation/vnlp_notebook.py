"""Điều phối notebook 09/10; chỉ tiến trình con trên PC chạy framework."""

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
        raise ValueError("CCT/LPRNet đang dùng tối đa chín ký tự; cần sửa head, không cắt nhãn")
    return {"profile": str(PROFILE), "dataset": cfg["dataset"],
            "fingerprint": cfg["dataset_fingerprint"], "splits": manifest["split_summary"],
            "models": cfg["models"], "output": str(directory()),
            "checks": "Mới đọc manifest; suite kiểm toàn bộ checksum trước train/benchmark."}


@with_profile
def prepare():
    select_profile()
    return run(python_for("cct"), "-m", "ocr.adaptation.suite", "prepare")


@with_profile
def train_model(name):
    select_profile()
    # Suite tự kiểm GPU5070, dữ liệu, resume, best-val và FP32 export.
    return run(python_for("cct"), "-m", "ocr.adaptation.suite", "run", "--model", name)


@with_profile
def smoke_vietlpr():
    """Kiểm nguồn V2 trên ít mẫu VNLP; kết quả không vào thư mục model chính."""
    return run(python_for("cct"), "-m", "ocr.smoke", "--vnlp", "--device", "cuda", "--full-size")


@with_profile
def model_status():
    select_profile()
    result = []
    for model in settings()["models"]:
        folder = directory(model["name"])
        frozen = folder / "frozen.json"
        result.append({"Model": model["name"], "Train/export": "Đã có frozen; cần kiểm SHA" if frozen.is_file() else "Chưa hoàn tất",
                       "ONNX": str(folder / "onnx")})
    return result


@with_profile
def benchmark(resume=True):
    select_profile()
    python = ROOT / ".venv-benchmark/Scripts/python.exe"
    if not python.is_file():
        raise FileNotFoundError("Chưa có .venv-benchmark trên PC; xem scripts/setup_pc.ps1")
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
    folder = (directory() / "benchmark" / Path(read_json(pointer)["run_dir"]).name).resolve()
    if not folder.is_relative_to((directory() / "benchmark").resolve()):
        raise ValueError("Kết quả nằm ngoài lượt VNLP")
    manifest = read_json(folder / "manifest.json")
    if manifest["settings"] != settings() or read_json(folder / "state.json")["status"] != "complete":
        raise ValueError("Kết quả chưa hoàn tất hoặc khác profile VNLP")
    # Hiển thị bản bảng đã chốt, cho phép đọc trên laptop sau khi chuyển từ PC.
    return (folder / "comparison.md").read_text(encoding="utf-8")
