"""Cấu hình portable và checksum cho lượt so sánh mới."""

import hashlib
import json
import os
import time
from pathlib import Path

from ocr.config import ROOT, save_json

CONFIG = ROOT / "configs/ocr/adaptation.json"


def config_path():
    """Notebook mới chọn profile riêng; mặc định vẫn là hồ sơ v2 cũ."""
    path = Path(os.environ.get("VN_LPR_OCR_CONFIG", CONFIG))
    return path if path.is_absolute() else ROOT / path


def settings():
    transition=ROOT/"runs/ocr_vnlp/configuration_transition.json"
    deadline=time.monotonic()+60
    while transition.is_file():
        try:
            state=json.loads(transition.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError):
            if time.monotonic()>deadline:raise RuntimeError("Unreadable configuration transition marker")
            time.sleep(.1)
            continue
        if state.get("status")!="updating" or state.get("owner_pid")==os.getpid():break
        if time.monotonic()>deadline:
            raise RuntimeError("Configuration transition did not finish; inspect configuration_transition.json")
        time.sleep(.1)
    cfg = json.loads(config_path().read_text(encoding="utf-8"))
    if cfg["precision"] != "FP32":
        raise ValueError("Lượt này chỉ dùng FP32")
    if cfg.get("profile") == "vnlp_seven_fp32_v1":
        run = (ROOT / cfg["run_dir"]).resolve()
        allowed = (ROOT / "runs/ocr_vnlp").resolve()
        trial = cfg.get("trial_context")
        valid_run = run == allowed or (trial and run.is_relative_to(allowed / "tuning"))
        if (
            not valid_run
            or len(cfg["models"]) != 7
            or not all(m["train"] for m in cfg["models"])
        ):
            raise ValueError("Profile VNLP cần thư mục riêng và train đủ bảy OCR")
    return cfg


def entry(name):
    return next(m for m in settings()["models"] if m["name"] == name)


def directory(name=None):
    root = ROOT / settings()["run_dir"]
    return root / name if name else root


def training_for(name):
    """Mỗi model có tham số riêng, không đổi thông số model khác."""
    return {**settings()["training"], **entry(name).get("training", {})}


def prepared_directory():
    cfg = settings()
    return ROOT / cfg.get("prepared_data_dir", str(directory() / "data"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def code_signature():
    paths = sorted(Path(__file__).parent.glob("*.py"))
    paths += [
        ROOT / "ocr" / name
        for name in (
            "data.py",
            "metrics.py",
            "cpu_protocol.py",
            "paddle_suite_runtime.py",
            "public_vn_runtime.py",
        )
    ]
    if settings().get("profile") == "vnlp_seven_fp32_v1":
        paths += [ROOT / "configs/ocr/vnlp_automation.json"]
        paths += [ROOT / "scripts/paddle_training_worker.py"]
        if settings().get("quality_policy"):
            paths += [ROOT / settings()["quality_policy"]]
        paths += [
            ROOT / "ocr" / n
            for n in ("train_torch.py", "export.py", "upstream.py", "torch_models.py")
        ]
        paths += sorted((ROOT / "third_party/VietLPR_v2").glob("*.py"))
    return hashlib.sha256(
        config_path().read_bytes() + b"".join(p.read_bytes() for p in paths)
    ).hexdigest()


def check_fp32(path):
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    if any(
        t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer
    ):
        raise ValueError("ONNX phải gói trọng số trong một file")
    if any(
        t.data_type in (onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16)
        for t in model.graph.initializer
    ):
        raise ValueError("Model còn trọng số FP16/BF16")
    forbidden = {
        "QuantizeLinear",
        "DequantizeLinear",
        "MatMulNBits",
        "DynamicQuantizeLinear",
        "QLinearConv",
        "QLinearMatMul",
        "ConvInteger",
        "MatMulInteger",
    }
    if any(n.op_type in forbidden for n in model.graph.node):
        raise ValueError("Không nhận graph lượng tử hoá")
    onnx.checker.check_model(model)
    return digest(path)


def freeze(name, details):
    from .data import verify_dataset
    from ocr.data import read_split, split_signature

    cfg = settings()
    verify_dataset()
    base = directory(name)
    files = {
        p.relative_to(base).as_posix(): digest(p)
        for p in sorted((base / "onnx").glob("*"))
        if p.is_file()
    }
    if not files:
        raise ValueError("Chưa có model ONNX")
    for p in (base / "onnx").glob("*.onnx"):
        check_fp32(p)
    state = {
        "name": name,
        "precision": "FP32",
        "files": files,
        "dataset": cfg["dataset_fingerprint"],
        "val_signature": split_signature(
            read_split(ROOT / cfg["dataset"], "val", "det")
        ),
        "training_config": cfg,
        "export_code_signature": code_signature(),
        "selection_split": "val",
        "details": details,
        "smoke_only": bool(cfg.get("smoke_limit")),
    }
    save_json(base / "frozen.json", state)
    return state


def validate_frozen(name):
    base = directory(name)
    state = read_json(base / "frozen.json")
    if (
        state["name"] != name
        or state["precision"] != "FP32"
        or state["dataset"] != settings()["dataset_fingerprint"]
        or state["training_config"] != settings()
    ):
        raise ValueError("Model khác tên, precision, dataset hoặc cấu hình train")
    if state.get("smoke_only") and not settings().get("smoke_limit"):
        raise ValueError("Không dùng model smoke làm model chính")
    if any(digest(base / p) != sha for p, sha in state["files"].items()):
        raise ValueError("Model hoặc cấu hình suy luận đã thay đổi")
    return state
