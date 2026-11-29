"""Train VietLPR công bố V1 bằng đúng kiến trúc/luồng nguồn V2 đã chốt."""

from pathlib import Path

from ocr.config import ROOT, load_config, save_json
from .common import settings, directory, entry, freeze, read_json


def native_config():
    profile = settings()
    model = entry("VietLPR_v1")
    if not model["train"] or not profile.get("dataset_manifest"):
        raise ValueError("Chỉ profile dữ liệu mới được train lại VietLPR")
    cfg = load_config(ROOT / model["source_config"])
    if cfg["name"] != "vietlpr_v2" or cfg["input_protocol"] != "notebook_v2":
        raise ValueError("VietLPR_v1 phải là nguồn V2 đổi tên")
    cfg["dataset"] = str((ROOT / profile["dataset"]).resolve())
    cfg["run_dir"] = str(directory("VietLPR_v1").resolve())
    cfg["seed"] = profile["seed"]
    cfg["dataset_fingerprint"] = profile["dataset_fingerprint"]
    cfg["train"].update(model.get("source_training", {}))
    return cfg


def train():
    from .preflight import check_torch
    from ocr.train_torch import train as source_train

    check_torch()
    cfg = native_config()
    for task in ("det", "rec"):
        # Resume đúng thư mục mới; không lấy trọng số lượt v2 cũ.
        source_train(
            cfg, task, device="cuda", resume=True, limit=settings().get("smoke_limit")
        )
    save_json(
        directory("VietLPR_v1") / "progress.json",
        {
            "complete": True,
            "public_name": "VietLPR_v1",
            "architecture": "vietlpr_v2",
            "dataset": settings()["dataset_fingerprint"],
            "config": cfg,
        },
    )


def export():
    from ocr.export import export as source_export

    cfg = native_config()
    state = read_json(directory("VietLPR_v1") / "progress.json")
    if not state.get("complete") or state["config"] != cfg:
        raise ValueError("Chưa train xong VietLPR theo profile mới")
    output = Path(source_export(cfg))
    save_json(output / "runtime.json", {"family": "vietlpr"})
    return freeze(
        "VietLPR_v1",
        {
            "training_performed": True,
            "architecture": "vietlpr_v2",
            "renamed_from": "VietLPR_v2",
            "initialization": "random",
            "source_reference": cfg["source_reference"],
            "selection": "native EMA, val Hm+IoU for DET; val ACC-0.1*CER for REC",
            "conversion_checks": read_json(output / "export_check.json"),
        },
    )
