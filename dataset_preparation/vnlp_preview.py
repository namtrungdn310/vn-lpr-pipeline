"""Xem nguồn, đề xuất DET/REC và cặp nghi cùng nguồn trong notebook 08."""

import io
import math
import random
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import vnlp
from .geometry import rectify_crop
from .preview import font


def jpeg_bytes(sheet):
    stream = io.BytesIO()
    sheet.save(stream,format="JPEG",quality=87)
    return stream.getvalue()


def source_grid(planned, cfg=None, count=9, seed=42, sample_ids=None):
    cfg=cfg or vnlp.config()
    rows=planned["images"]
    if sample_ids is not None:
        wanted=set(sample_ids)
        rows=[r for r in rows if r["sample_id"] in wanted]
    rows=random.Random(seed).sample(rows,min(count,len(rows)))
    if not rows:
        return None
    sheet=Image.new("RGB",(1200,300*math.ceil(len(rows)/3)),"white")
    draw=ImageDraw.Draw(sheet)
    with zipfile.ZipFile(vnlp.ROOT/cfg["source_zip"]) as archive:
        for i,row in enumerate(rows):
            x,y=i%3*400,i//3*300
            draw.text((x+7,y+4),row["text"]+" | "+row["split"],font=font(17),fill="black")
            pixels=np.asarray(Image.open(io.BytesIO(archive.read(row["source"]))).convert("RGB"))
            full=Image.fromarray(pixels)
            panel=ImageOps.contain(full,(185,220))
            pd=ImageDraw.Draw(panel)
            sx,sy=panel.width/full.width,panel.height/full.height
            x1,y1,x2,y2=row["bbox"]
            pd.rectangle((x1*sx,y1*sy,x2*sx,y2*sy),outline="#1565c0",width=2)
            crop=ImageOps.contain(full.crop(tuple(row["bbox"])),(195,220))
            sheet.paste(panel,(x+5,y+31));sheet.paste(crop,(x+200,y+31))
            draw.text((x+7,y+257),row["subset"],font=font(14),fill="#555555")
            draw.text((x+7,y+278),row["sample_id"],font=font(13),fill="#555555")
    return sheet


def proposal_grid(planned, proposals, cfg=None, count=6, seed=42, subset=None, sample_ids=None):
    cfg=cfg or vnlp.config()
    decisions=vnlp.read_decisions(cfg)
    rows={r["sample_id"]:r for r in planned["images"]}
    items=[p for p in proposals["images"] if subset is None or rows[p["sample_id"]]["subset"]==subset]
    if sample_ids is not None:
        wanted=set(sample_ids);items=[p for p in items if p["sample_id"] in wanted]
    items=random.Random(seed).sample(items,min(count,len(items)))
    if not items:
        return None
    sheet=Image.new("RGB",(1240,310*math.ceil(len(items)/2)),"#f5f5f5")
    draw=ImageDraw.Draw(sheet)
    colors=("#00852d","#c45200")
    with zipfile.ZipFile(vnlp.ROOT/cfg["source_zip"]) as archive:
        for i,p in enumerate(items):
            row=rows[p["sample_id"]];x,y=i%2*620,i//2*310
            decision=decisions.get(p['sample_id'],{})
            reviewed=(decision.get('action')=='approve' and
                      decision.get('proposal_signature')==p.get('proposal_signature'))
            excluded=decision.get('action')=='exclude'
            objects=decisions[p['sample_id']]['objects'] if reviewed else p['objects']
            automatic=reviewed and decision.get('review_kind','').startswith('automatic')
            label='LOẠI' if excluded else 'QUA KIỂM TỰ ĐỘNG' if automatic else 'ĐÃ DUYỆT' if reviewed else 'ĐỀ XUẤT'
            draw.text((x+8,y+4),f"{label} {row['text']} | {row['split']}",font=font(17),fill="black")
            image=Image.fromarray(vnlp.read_plate(row,archive))
            panel=ImageOps.contain(image,(292,210))
            pd=ImageDraw.Draw(panel)
            sx,sy=panel.width/image.width,panel.height/image.height
            for j,obj in enumerate(objects):
                points=[(a*sx,b*sy) for a,b in obj["points"]]
                pd.line(points+[points[0]],fill=colors[j],width=2)
                try:
                    crop=rectify_crop(image,obj["points"],preserve_text_order=True)
                    crop=ImageOps.contain(crop,(285,72))
                    sheet.paste(crop,(x+320,y+58+j*100))
                except ValueError:
                    pass
                draw.text((x+320,y+35+j*100),obj["transcription"],font=font(17),fill=colors[j])
            if not objects:
                draw.text((x+320,y+65),"KHÔNG GIỮ REC" if excluded else "CHƯA TẠO REC",font=font(18),fill="#b45309")
                draw.text((x+320,y+95),"Không đủ bằng chứng vùng chữ",font=font(15),fill="#555555")
                reason=decision.get('reason') or p.get('error','Cần xem lại')
                draw.text((x+320,y+125),reason[:38],font=font(13),fill="#555555")
            sheet.paste(panel,(x+8,y+40))
            draw.text((x+8,y+260),p["sample_id"],font=font(14),fill="#444444")
            note='Đã loại khỏi bộ bàn giao' if excluded else 'Đối chiếu tự động với nhãn nguồn' if automatic else 'Đã đối chiếu chữ và vùng crop' if reviewed else "Cần duyệt trực quan" if p.get("all_native_supported") else "Cần kiểm kỹ box/ngắt dòng"
            draw.text((x+8,y+282),note,font=font(15),fill="#b45309")
    return sheet


def near_grid(planned, candidates, cfg=None, count=6, cross_split_only=True):
    cfg=cfg or vnlp.config()
    by_id={r["sample_id"]:r for r in planned["images"]}
    pairs=[p for p in candidates["pairs"] if not cross_split_only or by_id[p["left"]]["split"]!=by_id[p["right"]]["split"]][:count]
    if not pairs:
        return None
    sheet=Image.new("RGB",(1200,300*len(pairs)),"white")
    draw=ImageDraw.Draw(sheet)
    with zipfile.ZipFile(vnlp.ROOT/cfg["source_zip"]) as archive:
        for i,pair in enumerate(pairs):
            y=i*300
            draw.text((8,y+3),"CẶP CẦN DUYỆT "+pair["pair_id"],font=font(16),fill="#b45309")
            for j,key in enumerate(("left","right")):
                row=by_id[pair[key]];x=j*600
                full=Image.open(io.BytesIO(archive.read(row["source"]))).convert("RGB")
                panel=ImageOps.contain(full,(285,215));crop=ImageOps.contain(full.crop(tuple(row["bbox"])),(290,215))
                sheet.paste(panel,(x+5,y+52));sheet.paste(crop,(x+300,y+52))
                draw.text((x+8,y+27),row["text"]+" | "+row["split"],font=font(17),fill="black")
                draw.text((x+8,y+277),row["sample_id"],font=font(14),fill="#555555")
    return sheet
