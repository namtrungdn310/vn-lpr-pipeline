"""Bootstrap trên đúng PC, tái dùng môi trường và dataset đã có."""

import os
import platform
import re
import subprocess
import zipfile

from ocr.config import ROOT
from .common import digest

ZIP_SHA = "649a9dd30290b295e87a65bbb88efcabbe03295cc5068f142a0897d164163419"


def is_reference_cpu(cpu):
    return re.search(r"\bi5-14600KF?\b", cpu, re.IGNORECASE) is not None


def guard(gpu=False):
    if os.name != "nt":
        raise RuntimeError("Luồng tự động yêu cầu PC Windows11 đã chốt.")
    import winreg

    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if not is_reference_cpu(cpu):
        raise RuntimeError(
            "Chỉ chạy Run All trên PC i5-14600K/KF; laptop dùng xem notebook."
        )
    result = {"cpu": cpu, "platform": platform.platform()}
    if gpu:
        try:
            text = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise RuntimeError(
                "Không nhận driver NVIDIA. Cài/cập nhật driver RTX5070 rồi Run All lại."
            ) from e
        cards = [line.rsplit(",", 1) for line in text.strip().splitlines()]
        if not any(
            "RTX 5070" in name and float(memory) >= 11000 for name, memory in cards
        ):
            raise RuntimeError(
                "Cần RTX5070 12GB trên PC; không cài GPU framework lên laptop."
            )
        result["gpu"] = text.strip()
    return result


def environment_healthy(kind):
    folder = {
        "torch": ".venv-train-torch",
        "paddle": ".venv-train-paddle",
        "paddle_export": ".venv-paddle-export",
        "benchmark": ".venv-benchmark",
    }[kind]
    python = ROOT / folder / "Scripts/python.exe"
    if not python.is_file():
        return False
    code = {
        "torch": "import torch,keras,onnx,onnxruntime,albumentations,pandas,h5py,pydantic; assert torch.__version__.split('+')[0]=='2.8.0'; assert torch.cuda.is_available(); assert '5070' in torch.cuda.get_device_name(0)",
        "paddle": "import paddle,skimage,lmdb,rapidfuzz,einops; assert paddle.__version__=='3.2.2'; assert paddle.is_compiled_with_cuda()",
        "paddle_export": "import paddle,paddle2onnx,onnxruntime; assert paddle.__version__=='3.1.1'; assert not paddle.is_compiled_with_cuda(); assert paddle2onnx.__version__=='2.1.0'",
        "benchmark": "import onnx,onnxruntime,cv2,numpy,psutil,scipy; from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer; assert onnxruntime.__version__=='1.20.1'; assert onnx.__version__=='1.17.0'; assert numpy.__version__=='1.26.4'; assert cv2.__version__=='4.11.0'",
    }[kind]
    env = {**os.environ, "KERAS_BACKEND": "torch", "PYTHONIOENCODING": "utf-8"}
    try:
        probe = subprocess.run(
            [str(python), "-B", "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            timeout=120,
        )
        return probe.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def ensure_environments(training=True):
    guard(gpu=training)
    kinds = (
        ("torch", "paddle", "paddle_export", "benchmark")
        if training
        else ("benchmark",)
    )
    if not all(environment_healthy(k) for k in kinds):
        if not training:
            raise RuntimeError(
                "Môi trường benchmark chưa hợp lệ; chạy Run All notebook09 để tự chuẩn bị."
            )
        cache = ROOT / "runs/pc_setup"
        cache.mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            "PIP_CACHE_DIR": str(cache / "pip_cache"),
            "TORCH_HOME": str(cache / "torch"),
            "KERAS_HOME": str(cache / "keras"),
            "PYTHONIOENCODING": "utf-8",
        }
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ROOT / "scripts/setup_pc.ps1"),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        if not all(environment_healthy(k) for k in kinds):
            raise RuntimeError(
                "Cài xong nhưng framework chưa qua kiểm; xem lỗi preflight."
            )
    if training:
        from .suite import python_for, checked_run

        # Checkout đã pin và đăng ký package CCT, kể cả khi venv cũ đã có.
        checked_run(
            [python_for("cct"), "-m", "ocr.adaptation.preflight", "sources"],
            ROOT / "runs/ocr_vnlp/logs/source_setup.log",
        )
    return {k: "ready" for k in kinds}


def ensure_dataset(cfg):
    root = (ROOT / cfg["dataset"]).resolve()
    allowed = (ROOT / "data/prepared").resolve()
    if not root.is_relative_to(allowed):
        raise ValueError("Đích dataset vượt data/prepared")
    if not root.is_dir():
        choices = [
            ROOT / "vn-plate-dataset_vnlp.zip",
            allowed / "vn-plate-dataset_vnlp.zip",
            ROOT / "data/vn-plate-dataset_vnlp.zip",
        ]
        archive = next((p for p in choices if p.is_file()), None)
        if archive is None:
            raise FileNotFoundError(
                "Chép vn-plate-dataset_vnlp.zip vào gốc dự án hoặc data/prepared rồi Run All lại."
            )
        if digest(archive) != ZIP_SHA:
            raise ValueError("ZIP VNLP khác SHA đã chốt; không giải nén dữ liệu sai.")
        staging = allowed / (root.name + ".extracting")
        staging.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP lỗi CRC")
            for item in z.infolist():
                dest = (staging / item.filename).resolve()
                if not dest.is_relative_to(staging) or not item.filename.startswith(
                    root.name + "/"
                ):
                    raise ValueError("Đường dẫn ZIP vượt thư mục dataset")
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("ZIP chứa symlink")
            z.extractall(staging)
        (staging / root.name).rename(root)
        staging.rmdir()
    from dataset_preparation.verify_handoff import verify

    result = verify(root)
    if result["content_fingerprint"] != cfg["dataset_fingerprint"]:
        raise ValueError("Sai fingerprint dataset VNLP")
    return result
