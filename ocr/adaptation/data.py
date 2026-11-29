"""Giữ split đã chốt; chỉ tạo đầu vào train/val, không dùng test."""

import csv
import json
from pathlib import Path

import cv2

from ocr.config import ROOT, save_json
from ocr.data import read_split, image, split_signature
from .common import settings, prepared_directory, digest, read_json


def verify_dataset():
    cfg = settings()
    baseline = read_json(ROOT / cfg.get("dataset_manifest", "metadata/baseline.json"))
    if baseline["content_fingerprint"] != cfg["dataset_fingerprint"]:
        raise ValueError("Baseline dataset khác bản đã chốt")
    root = ROOT / cfg["dataset"]
    if cfg.get("dataset_manifest"):
        if baseline.get("review_status") != "selected_images_checked":
            raise ValueError("Dataset mới chưa chốt kiểm dữ liệu")
        from dataset_preparation.verify_handoff import verify

        verify(root)
        return root
    for relative, expected in baseline["files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"Dataset bị thay đổi: {relative}")
    return root


def prepare():
    root = verify_dataset()
    out = prepared_directory()
    out.mkdir(parents=True, exist_ok=True)
    previous = (
        read_json(out / "manifest.json") if (out / "manifest.json").is_file() else None
    )
    recipe = digest(Path(__file__).with_name("preprocessing.py"))
    if (
        previous
        and previous.get("dataset") == settings()["dataset_fingerprint"]
        and previous.get("preprocessing") == recipe
        and previous.get("smoke_limit") == settings().get("smoke_limit")
        and previous.get("files")
        and all(
            (out / f).is_file() and digest(out / f) == h
            for f, h in previous["files"].items()
        )
    ):
        if all(
            (out / f"{split}_{branch}.txt").is_file()
            for split in ("train", "val")
            for branch in ("det", "rec")
        ) and all((out / f"{split}_cct.csv").is_file() for split in ("train", "val")):
            return out
    signatures = {}
    for split in ("train", "val"):
        for branch in ("det", "rec"):
            values = rows(split, branch)
            signatures[f"{split}/{branch}"] = split_signature(values)
            lines = []
            for row in values:
                payload = (
                    row["text"]
                    if branch == "rec"
                    else json.dumps(
                        [
                            {"transcription": text, "points": quad.tolist()}
                            for text, quad in zip(row["texts"], row["boxes"])
                        ],
                        ensure_ascii=False,
                    )
                )
                lines.append(
                    str(row["path"].resolve()).replace("\\", "/") + "\t" + payload
                )
            (out / f"{split}_{branch}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
        # CCT đọc toàn biển như lúc inference, không dùng box GT để crop.
        from .preprocessing import cct_image

        values = rows(split, "det")
        with (out / f"{split}_cct.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_path", "plate_text"])
            for i, row in enumerate(values):
                if i % 100 == 0:
                    print(f"CCT {split}: {i}/{len(values)}", flush=True)
                if len(row["text"]) > 9:
                    raise ValueError("CCT nguồn chỉ có chín slot; không cắt nhãn")
                pixels = cct_image(image(row["path"]))
                target = out / "cct" / split / f"{i:06d}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                success, encoded = cv2.imencode(".png", pixels)
                if not success:
                    raise ValueError("Không ghi được ảnh train CCT")
                encoded.tofile(target)
                writer.writerow([target.relative_to(out).as_posix(), row["text"]])
    save_json(
        out / "manifest.json",
        {
            "dataset": settings()["dataset_fingerprint"],
            "signatures": signatures,
            "splits": ["train", "val"],
            "test_used": False,
            "smoke_limit": settings().get("smoke_limit"),
            "preprocessing": recipe,
            "files": {
                p.relative_to(out).as_posix(): digest(p)
                for p in sorted(out.rglob("*"))
                if p.is_file() and p.name != "manifest.json"
            },
        },
    )
    return out


def rows(split, branch="det"):
    cfg = settings()
    if cfg.get("smoke_limit") and split not in ("train", "val"):
        raise ValueError("Model smoke không được đọc test")
    values = read_split(ROOT / cfg["dataset"], split, branch)
    return values[: cfg["smoke_limit"]] if cfg.get("smoke_limit") else values
