"""Xem nguồn, đề xuất DET/REC trong notebook 08."""

import io
import math
import random
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import vnlp
from .geometry import rectify_crop


def font(size):
    for name in ("C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def jpeg_bytes(sheet):
    stream = io.BytesIO()
    sheet.save(stream, format="JPEG", quality=87)
    return stream.getvalue()


def source_grid(planned, cfg=None, count=9, seed=42):
    cfg = cfg or vnlp.config()
    rows = planned["images"]
    rows = random.Random(seed).sample(rows, min(count, len(rows)))
    if not rows:
        return None
    sheet = Image.new("RGB", (1200, 300 * math.ceil(len(rows) / 3)), "white")
    draw = ImageDraw.Draw(sheet)
    with zipfile.ZipFile(vnlp.ROOT / cfg["source_zip"]) as archive:
        for i, row in enumerate(rows):
            x, y = i % 3 * 400, i // 3 * 300
            draw.text((x + 7, y + 4), row["text"] + " | " + row["split"], font=font(17), fill="black")
            with Image.open(io.BytesIO(archive.read(row["source"]))) as source:
                full = source.convert("RGB")
            panel = ImageOps.contain(full, (185, 220))
            pd = ImageDraw.Draw(panel)
            sx, sy = panel.width / full.width, panel.height / full.height
            x1, y1, x2, y2 = row["bbox"]
            pd.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline="#1565c0", width=2)
            crop = ImageOps.contain(full.crop(tuple(row["bbox"])), (195, 220))
            sheet.paste(panel, (x + 5, y + 31))
            sheet.paste(crop, (x + 200, y + 31))
            draw.text((x + 7, y + 257), row["subset"], font=font(14), fill="#555555")
            draw.text((x + 7, y + 278), row["sample_id"], font=font(13), fill="#555555")
    return sheet


def _review_summary(proposal, decision):
    if decision.get("action") == "exclude":
        return "LOẠI", "Đã loại khỏi bộ bàn giao", proposal["objects"]
    signature = proposal.get("proposal_signature")
    if (
        decision.get("action") == "approve"
        and signature
        and decision.get("proposal_signature") == signature
    ):
        if decision.get("review_kind", "").startswith("automatic"):
            return "QUA KIỂM TỰ ĐỘNG", "Đối chiếu tự động với nhãn nguồn", decision["objects"]
        return "ĐÃ DUYỆT", "Đã đối chiếu chữ và vùng crop", decision["objects"]
    note = "Cần duyệt trực quan" if proposal.get("all_native_supported") else "Cần kiểm kỹ box/ngắt dòng"
    return "ĐỀ XUẤT", note, proposal["objects"]


def proposal_grid(planned, proposals, cfg=None, count=6, seed=42, subset=None):
    cfg = cfg or vnlp.config()
    decisions = vnlp.read_decisions(cfg)
    rows = {r["sample_id"]: r for r in planned["images"]}
    items = [
        p for p in proposals["images"] if subset is None or rows[p["sample_id"]]["subset"] == subset
    ]
    items = random.Random(seed).sample(items, min(count, len(items)))
    if not items:
        return None
    sheet = Image.new("RGB", (1240, 310 * math.ceil(len(items) / 2)), "#f5f5f5")
    draw = ImageDraw.Draw(sheet)
    colors = ("#00852d", "#c45200")
    with zipfile.ZipFile(vnlp.ROOT / cfg["source_zip"]) as archive:
        for i, p in enumerate(items):
            row = rows[p["sample_id"]]
            x, y = i % 2 * 620, i // 2 * 310
            decision = decisions.get(p["sample_id"], {})
            excluded = decision.get("action") == "exclude"
            label, note, objects = _review_summary(p, decision)
            draw.text(
                (x + 8, y + 4), f"{label} {row['text']} | {row['split']}", font=font(17), fill="black"
            )
            image = Image.fromarray(vnlp.read_plate(row, archive))
            panel = ImageOps.contain(image, (292, 210))
            pd = ImageDraw.Draw(panel)
            sx, sy = panel.width / image.width, panel.height / image.height
            for j, obj in enumerate(objects):
                points = [(a * sx, b * sy) for a, b in obj["points"]]
                pd.line(points + [points[0]], fill=colors[j], width=2)
                try:
                    crop = rectify_crop(image, obj["points"], preserve_text_order=True)
                    crop = ImageOps.contain(crop, (285, 72))
                    sheet.paste(crop, (x + 320, y + 58 + j * 100))
                except ValueError:
                    pass
                draw.text(
                    (x + 320, y + 35 + j * 100), obj["transcription"], font=font(17), fill=colors[j]
                )
            if not objects:
                draw.text(
                    (x + 320, y + 65),
                    "KHÔNG GIỮ REC" if excluded else "CHƯA TẠO REC",
                    font=font(18),
                    fill="#b45309",
                )
                draw.text(
                    (x + 320, y + 95), "Không đủ bằng chứng vùng chữ", font=font(15), fill="#555555"
                )
                reason = decision.get("reason") or p.get("error", "Cần xem lại")
                draw.text((x + 320, y + 125), reason[:38], font=font(13), fill="#555555")
            sheet.paste(panel, (x + 8, y + 40))
            draw.text((x + 8, y + 260), p["sample_id"], font=font(14), fill="#444444")
            draw.text((x + 8, y + 282), note, font=font(15), fill="#b45309")
    return sheet
