"""Đánh giá ứng viên bằng toàn bộ val; không đọc test khi chọn model."""

import argparse
import re

from ocr.config import save_json
from ocr.metrics import text_scores
from ocr.data import image, split_signature
from .common import settings, directory, validate_frozen, code_signature, read_json
from .data import rows
from .runtime import pipeline


def curves(name):
    base = directory(name)
    family = next(m["family"] for m in settings()["models"] if m["name"] == name)
    if family in ("cct", "lprnet"):
        p = base / "history.json"
        return {"rec": read_json(p) if p.exists() else []}
    if family == "vietlpr":
        return {t: read_json(base / f"{t}_history.json") for t in ("det", "rec")}
    result = {}
    for task in ("det", "rec"):
        path = base / task / "train_console.log"
        records = []
        epoch = None
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.search(r"epoch:\s*\[?(\d+)", line)
                if m:
                    epoch = int(m[1])
                if "cur metric" in line and epoch is not None:
                    key = "hmean" if task == "det" else "acc"
                    metric = re.search(r"\b" + key + r":\s*([\d.eE+-]+)", line)
                    if metric:
                        records.append({"epoch": epoch, "score": float(metric[1])})
        result[task] = records
    return result


def assess(name):
    from ocr import cpu_protocol
    import cv2

    context = cpu_protocol.apply()
    cv2.setNumThreads(1)
    frozen = validate_frozen(name)
    val = rows("val", "det")
    signature = code_signature()
    path = directory(name) / "assessment.json"
    if path.exists():
        old = read_json(path)
        if (
            old["model"] == frozen
            and old["code_signature"] == signature
            and old["val_signature"] == split_signature(val)
        ):
            return old
        raise ValueError("Assessment khác model/code/val")
    infer = pipeline(name, settings()["benchmark"]["threads"])
    predictions = [infer(image(r["path"]))["text"] for r in val]
    scores = text_scores(predictions, [r["text"] for r in val])
    if any(not __import__("math").isfinite(scores[k]) for k in ("ACC", "CER")):
        raise ValueError("Val metric không hữu hạn")
    cpu_protocol.check(context)
    state = {
        "model": frozen,
        "code_signature": signature,
        "val_signature": split_signature(val),
        "scores": scores,
        "curves": curves(name),
        "selection_split": "val",
        "test_read": False,
    }
    save_json(path, state)
    save_json(
        directory(name) / "val_predictions.json",
        [
            {"image": r["relative"], "GT": r["text"], "prediction": p}
            for r, p in zip(val, predictions)
        ],
    )
    print(name, "FULL VAL:", scores, flush=True)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    assess(parser.parse_args().model)
