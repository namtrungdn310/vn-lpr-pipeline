"""Chuẩn bị VNLP mới; giữ nguyên dataset và model đã chốt trước đây."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image

from .dataset import Dataset, SPLITS, validate_text
from .geometry import encoded_jpeg, intersection_area, rectify_crop, validate_quad
from .io import sha256_file
from .vnlp_bounds import locate_rows

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/dataset/vnlp.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def config(path=CONFIG):
    cfg = read_json(path)
    if cfg["schema"] != 1 or cfg["review_required"] is not True:
        raise ValueError("Cấu hình phải yêu cầu duyệt trước khi xuất")
    if set(cfg["split_ratios"]) != set(SPLITS) or not math.isclose(sum(cfg["split_ratios"].values()), 1):
        raise ValueError("Tỉ lệ train/val/test không hợp lệ")
    if any(v <= 0 for v in cfg["split_ratios"].values()):
        raise ValueError("Mỗi tập phải có tỉ lệ dương")
    return cfg


def work(cfg=None):
    return ROOT / (cfg or config())["work_dir"]


def verify_source(cfg=None):
    """Kiểm nguồn một lần; cache gắn với SHA cấu hình và trạng thái file."""
    cfg = cfg or config()
    path = ROOT / cfg["source_zip"]
    stat = path.stat()
    identity = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "expected_sha256": cfg["source_sha256"]}
    receipt_path = work(cfg) / "source_receipt.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("identity") == identity and receipt.get("crc_verified") is True:
            return receipt
    actual = sha256_file(path)
    if actual != cfg["source_sha256"]:
        raise ValueError("ZIP khác nguồn VNLP đã chốt; không tiếp tục")
    with zipfile.ZipFile(path) as archive:
        images = [m for m in archive.infolist() if m.filename.lower().endswith(".jpg")]
        if len(images) != cfg["source_images"] or len({m.filename for m in images}) != len(images):
            raise ValueError("Số ảnh hoặc tên ảnh trong ZIP không đúng")
        if archive.testzip() is not None:
            raise ValueError("ZIP có file lỗi CRC")
    receipt = {"identity": identity, "sha256": actual, "crc_verified": True,
               "images": len(images), "verified_utc": datetime.now(timezone.utc).isoformat()}
    save_json(receipt_path, receipt)
    return receipt


def image_features(pixels):
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coeff = cv2.dct(small)[:8, :8]
    bits = coeff > np.median(coeff.ravel()[1:])
    bits[0, 0] = False
    phash = int.from_bytes(np.packbits(bits).tobytes(), "big")
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
    return phash, dhash


def parse_name(name):
    path = Path(name)
    parts = path.stem.split("_")
    if len(parts) != 8 or not all(s.isdigit() for s in parts[:3] + parts[-4:]):
        raise ValueError("Tên ảnh VNLP sai cấu trúc: " + name)
    text = parts[3].upper()
    validate_text(text)
    return {"source": name, "sample_id": hashlib.sha256(name.encode()).hexdigest()[:24],
            "subset": path.parent.name, "source_text": text, "text": text,
            "bbox": list(map(int, parts[-4:]))}


def inventory(cfg=None):
    cfg = cfg or config()
    verify_source(cfg)
    path = work(cfg) / "inventory.json"
    key = signature({"source_sha256": cfg["source_sha256"], "schema": 1})
    if path.exists():
        result = read_json(path)
        if result.get("signature") == key:
            return result
    cv2.setNumThreads(1)
    archive = zipfile.ZipFile(ROOT / cfg["source_zip"])
    names = [m.filename for m in archive.infolist() if m.filename.lower().endswith(".jpg")]

    def examine(name):
        row = parse_name(name)
        content = archive.read(name)
        pixels = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError("Ảnh không giải mã được: " + name)
        h, w = pixels.shape[:2]
        x1, y1, x2, y2 = row["bbox"]
        if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
            raise ValueError("Box XYXY vượt biên: " + name)
        crop = pixels[y1:y2, x1:x2]
        p, d = image_features(crop)
        fp, fd = image_features(pixels)
        row.update({"image_sha256": hashlib.sha256(content).hexdigest(),
                    "image_pixel_sha256": hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest(),
                    "crop_pixel_sha256": hashlib.sha256(str(crop.shape).encode() + crop.tobytes()).hexdigest(),
                    "width": crop.shape[1], "height": crop.shape[0],
                    "phash": p, "dhash": d, "full_phash": fp, "full_dhash": fd})
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=cfg["proposals"]["workers"]) as pool:
        for row in pool.map(examine, names):
            rows.append(row)
            if len(rows) % 5000 == 0:
                print(f"Kiểm nguồn: {len(rows)}/{len(names)}", flush=True)
    archive.close()
    result = {"signature": key, "source_sha256": cfg["source_sha256"], "images": rows,
              "summary": {"images": len(rows), "plate_strings": len({r["text"] for r in rows}),
                          "subsets": dict(Counter(r["subset"] for r in rows)),
                          "text_lengths": dict(Counter(len(r["text"]) for r in rows)),
                          "decode_errors": 0, "invalid_source_boxes": 0}}
    save_json(path, result)
    return result


def source_reviews(rows, cfg=None):
    cfg = cfg or config()
    reviews = read_json(ROOT / cfg["source_reviews"])
    if reviews["source_sha256"] != cfg["source_sha256"]:
        raise ValueError("Quyết định duyệt không thuộc ZIP này")
    by_name = {r["source"]: r for r in rows}
    for link in reviews["identity_aliases"]:
        for evidence in link.get("evidence",[]):
            if by_name[evidence["source"]]["image_sha256"] != evidence["image_sha256"]:
                raise ValueError("Ảnh khác bằng chứng đã dùng gom nhóm nguồn")
    corrections = {}
    for item in reviews["corrections"]:
        row = by_name[item["source"]]
        if row["image_sha256"] != item["image_sha256"] or row["source_text"] != item["original_text"]:
            raise ValueError("Ảnh/nhãn nguồn khác bằng chứng đã xem")
        validate_text(item["text"])
        corrections[item["source"]] = item
    return reviews, corrections


def corrected_rows(data, cfg=None, decisions=None):
    cfg = cfg or config()
    rows = [dict(r) for r in data["images"]]
    reviews, corrections = source_reviews(rows, cfg)
    flags = defaultdict(list)
    for item in reviews["review_flags"]:
        flags[item["source"]].append(item["reason"])
    decisions = decisions if decisions is not None else read_decisions(cfg)
    for row in rows:
        if row["source"] in corrections:
            row["text"] = corrections[row["source"]]["text"]
        row["source_review_flags"] = flags[row["source"]]
        decision = decisions.get(row["sample_id"])
        if decision:
            if (decision.get("action") not in ("approve","exclude") or not str(decision.get("reason","")).strip()
                    or not str(decision.get("reviewer","")).strip()):
                raise ValueError("Quyết định duyệt thiếu hành động/lý do/người duyệt")
            if decision["image_sha256"] != row["image_sha256"]:
                raise ValueError("Quyết định duyệt thuộc ảnh khác")
        if decision and decision["action"] == "approve":
            x1,y1,x2,y2=row['bbox']
            validate_objects(decision["objects"],x2-x1,y2-y1)
            row["text"] = "".join(o["transcription"] for o in decision["objects"])
            validate_text(row["text"])
    return rows


def read_decisions(cfg=None):
    path = work(cfg) / "decisions.json"
    return read_json(path) if path.exists() else {}


def identity_groups(rows, aliases=()):
    """Không gom theo text REC từng dòng vì nhiều biển có cùng đầu số."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for row in rows:
        find(row["text"])
        if row.get("source_text"):
            # Giữ liên kết nguồn khi một nhãn được sửa sau lần gom nhóm đầu.
            union(row["text"],row["source_text"])
    for link in aliases:
        for text in link["labels"][1:]:
            union(link["labels"][0], text)
    for key in ("image_sha256", "image_pixel_sha256", "crop_pixel_sha256"):
        seen = {}
        for row in rows:
            if row[key] in seen:
                union(row["text"], seen[row[key]])
            seen[row[key]] = row["text"]
    groups = defaultdict(list)
    for row in rows:
        groups[find(row["text"])].append(row)
    result = []
    for items in groups.values():
        group_id = "vn_" + signature(sorted(r["source"] for r in items))[:24]
        result.append({"group_id": group_id, "stratum": "+".join(sorted({r["subset"] for r in items})),
                       "sample_ids": sorted(r["sample_id"] for r in items),
                       "texts": sorted({r["text"] for r in items})})
    return sorted(result, key=lambda g: g["group_id"])


def assign_splits(groups, ratios, seed):
    strata = defaultdict(list)
    for group in groups:
        strata[group["stratum"]].append(group)
    assignments = {}
    for items in strata.values():
        items.sort(key=lambda g: signature([seed, g["group_id"]]))
        counts = {split: int(len(items) * ratios[split]) for split in SPLITS}
        remainder = len(items) - sum(counts.values())
        order = sorted(SPLITS, key=lambda s: (-(len(items)*ratios[s]-counts[s]), SPLITS.index(s)))
        for split in order[:remainder]:
            counts[split] += 1
        offset = 0
        for split in SPLITS:
            for group in items[offset:offset+counts[split]]:
                assignments[group["group_id"]] = split
            offset += counts[split]
    return assignments


def assign_selected_splits(groups,rows,decisions,ratios,seed,minimum_groups=None):
    """Chỉ nhóm được giữ mới quyết định tỉ lệ split thành phẩm."""
    retained={sid for sid,d in decisions.items() if d['action']=='approve'}
    by_id={r['sample_id']:r for r in rows}
    selected_groups=[]
    for group in groups:
        members=[sid for sid in group['sample_ids'] if sid in retained]
        if members:
            selected_groups.append({**group,'stratum':'+'.join(sorted({by_id[s]['subset'] for s in members}))})
    assignments=assign_splits(selected_groups,ratios,seed)
    if minimum_groups and len(selected_groups)>=sum(minimum_groups.values()):
        # Chốt cỡ mẫu trước train; không nới chất lượng để tăng số test.
        counts=Counter(assignments.values())
        ordered=sorted(selected_groups,key=lambda g:signature(['minimum_holdout',seed,g['group_id']]))
        for destination in ('test','val','train'):
            while counts[destination]<minimum_groups[destination]:
                donors=[s for s in SPLITS if s!=destination and counts[s]>minimum_groups[s]]
                if not donors:raise ValueError('Không đủ ngân sách nhóm để chốt split')
                source=max(donors,key=lambda s:counts[s]-minimum_groups[s])
                group=next(g for g in ordered if assignments[g['group_id']]==source)
                assignments[group['group_id']]=destination
                counts[source]-=1;counts[destination]+=1
    return assignments


def plan(cfg=None):
    cfg = cfg or config()
    data = inventory(cfg)
    rows = corrected_rows(data, cfg)
    reviews, _ = source_reviews(rows, cfg)
    aliases = list(reviews["identity_aliases"])
    near_review_path = work(cfg)/"near_reviews.json"
    if near_review_path.exists():
        by_id = {r["sample_id"]:r for r in rows}
        for item in read_json(near_review_path).values():
            if item["decision"] != "same_family":
                continue
            a,b = by_id[item["left"]],by_id[item["right"]]
            if a["image_sha256"] != item["left_sha256"] or b["image_sha256"] != item["right_sha256"]:
                raise ValueError("Bằng chứng gom near-duplicate thuộc ảnh khác")
            aliases.append({"labels":[a["text"],b["text"]]})
    grouping_path=work(cfg)/"grouping_links.json"
    grouping=read_json(grouping_path) if grouping_path.exists() else None
    if grouping:
        if grouping['source_sha256']!=cfg['source_sha256']:
            raise ValueError('Liên kết nhóm không thuộc nguồn này')
        by_id={r['sample_id']:r for r in rows}
        for link in grouping['links']:
            a,b=by_id[link['left']],by_id[link['right']]
            if a['image_sha256']!=link['left_sha256'] or b['image_sha256']!=link['right_sha256']:
                raise ValueError('Liên kết cảnh/pixel thuộc ảnh nguồn khác')
            aliases.append({'labels':[a['text'],b['text']]})
    groups = identity_groups(rows, aliases)
    assignments = assign_splits(groups, cfg["split_ratios"], cfg["seed"])
    decisions=read_decisions(cfg)
    final_selection=(cfg.get('freeze_selected_splits',False) and set(decisions)=={r['sample_id'] for r in rows})
    if final_selection:
        assignments.update(assign_selected_splits(groups,rows,decisions,cfg['split_ratios'],cfg['seed'],cfg['minimum_export_groups']))
    by_sample = {sample: (group["group_id"], assignments[group["group_id"]])
                 for group in groups for sample in group["sample_ids"]}
    for row in rows:
        row["group_id"], row["split"] = by_sample[row["sample_id"]]
    summary = {split: {"groups": sum(assignments[g["group_id"]] == split for g in groups),
                       "det_images": sum(r["split"] == split for r in rows),
                       "estimated_rec_rows": sum((1 if r["subset"] == "one_row" else 2)
                                                 for r in rows if r["split"] == split)} for split in SPLITS}
    selected_summary={split:{'groups':len({r['group_id'] for r in rows if r['split']==split and decisions.get(r['sample_id'],{}).get('action')=='approve'}),
                             'det_images':sum(r['split']==split and decisions.get(r['sample_id'],{}).get('action')=='approve' for r in rows),
                             'rec_images':sum(len(decisions[r['sample_id']]['objects']) for r in rows if r['split']==split and decisions.get(r['sample_id'],{}).get('action')=='approve')}
                      for split in SPLITS}
    result = {"signature": signature({"config": cfg, "reviews": reviews, "decisions": decisions,'grouping':grouping}),
              "status": "frozen_selected_split" if final_selection else "draft_split_until_reviews_complete", "summary": summary,
              'selected_summary':selected_summary,"groups": groups,
              "images": rows}
    assert_no_leak(rows)
    save_json(work(cfg) / "split_plan.json", result)
    return result


def assert_no_leak(rows):
    for key in ("group_id", "text", "image_sha256", "image_pixel_sha256", "crop_pixel_sha256"):
        locations = defaultdict(set)
        for row in rows:
            locations[row[key]].add(row["split"])
        if any(len(splits) > 1 for splits in locations.values()):
            raise ValueError("Có giao nhau giữa các split: " + key)


def read_plate(row, archive):
    pixels = cv2.imdecode(np.frombuffer(archive.read(row["source"]), np.uint8), cv2.IMREAD_COLOR)
    x1, y1, x2, y2 = row["bbox"]
    return cv2.cvtColor(pixels[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)


def row_texts(text, subset):
    if subset == "one_row":
        return [text]
    if "NN" in text and text[:5].isdigit():
        top = 5
    elif subset == "two_rows_label_xe_may":
        top = len(text)-5 if len(text) >= 9 else len(text)-4
    else:
        top = 2
        while top < len(text) and text[top].isalpha():
            top += 1
    if not 2 < top < len(text)-2:
        raise ValueError("Chưa xác định được ngắt dòng từ nhãn nguồn")
    return [text[:top], text[top:]]


def proposal_one(row, archive):
    """Định vị toàn biển trước; không dựng box mặc định khi thiếu nét chữ."""
    rgb = read_plate(row, archive)
    h, w = rgb.shape[:2]
    record = {"sample_id": row["sample_id"], "source": row["source"],
              "image_sha256": row["image_sha256"], "text": row["text"],
              "status": "review_required", "objects": [], "diagnostics": []}
    try:
        texts = row_texts(row["text"], row["subset"])
        record.update(locate_rows(rgb,texts))
    except (ValueError, cv2.error) as error:
        record["error"] = str(error)
        record["objects"] = []
        record["all_native_supported"] = False
    record["proposal_signature"] = signature({k: record[k] for k in ("sample_id", "image_sha256", "text", "objects")})
    return record


_PROPOSAL_ARCHIVE = None


def _init_proposal_worker(path):
    global _PROPOSAL_ARCHIVE
    cv2.setNumThreads(1)
    _PROPOSAL_ARCHIVE = zipfile.ZipFile(path)


def _proposal_worker(row):
    return proposal_one(row, _PROPOSAL_ARCHIVE)


def read_proposal_ledger(ledger):
    """Chỉ phục hồi dòng cuối ghi dở; lỗi giữa file phải dừng để kiểm tra."""
    ledger=Path(ledger)
    if not ledger.exists():
        return {}
    content=ledger.read_bytes()
    lines=content.splitlines(keepends=True)
    complete={};valid_bytes=0;recovered=False
    for index,line in enumerate(lines):
        try:
            item=json.loads(line)
        except (json.JSONDecodeError,UnicodeDecodeError):
            if index != len(lines)-1:
                raise ValueError("Checkpoint proposal lỗi ở giữa file")
            ledger.with_suffix('.incomplete_tail.bak').write_bytes(line)
            temporary=ledger.with_suffix('.recovered')
            temporary.write_bytes(content[:valid_bytes]);temporary.replace(ledger)
            recovered=True
            break
        complete[item['sample_id']]=item
        valid_bytes+=len(line)
    if content and not recovered and not content.endswith(b'\n'):
        with ledger.open('ab') as stream:
            stream.write(b'\n')
    return complete


def propose_all(planned=None, cfg=None, limit=None):
    cfg = cfg or config()
    planned = planned or plan(cfg)
    code_key = signature([inspect.getsource(row_texts), inspect.getsource(proposal_one),
                          sha256_file(Path(__file__).parent / "vnlp_bounds.py"),
                          annotation_model_identity(),
                          sha256_file(Path(__file__).parent / "geometry.py")])
    key = signature([cfg["source_sha256"], code_key, [(r["sample_id"], r["text"]) for r in planned["images"]]])
    folder = work(cfg) / "proposals" / key[:24]
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / "rows.jsonl"
    complete = read_proposal_ledger(ledger)
    selected = planned["images"] if limit is None else planned["images"][:limit]
    missing = [r for r in selected if r["sample_id"] not in complete]
    cv2.setNumThreads(1)
    with ledger.open("a", encoding="utf-8") as stream, ProcessPoolExecutor(
            max_workers=cfg["proposals"]["workers"],initializer=_init_proposal_worker,
            initargs=(str(ROOT/cfg["source_zip"]),)) as pool:
        for item in pool.map(_proposal_worker, missing, chunksize=16):
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            stream.flush()
            complete[item["sample_id"]] = item
            if len(complete) % 1000 == 0:
                print(f"Đề xuất DET/REC: {len(complete)}/{len(planned['images'])}", flush=True)
    decisions=read_decisions(cfg)
    pending=sum(
        r['sample_id'] not in decisions or
        (decisions[r['sample_id']]['action']=='approve' and
         decisions[r['sample_id']]['proposal_signature'] != complete[r['sample_id']]['proposal_signature'])
        for r in selected)
    result = {"signature": key, "ledger": str(ledger.relative_to(ROOT)),
              "images": [complete[r["sample_id"]] for r in selected],
              "summary": {"proposed_images": len(selected),
                          "native_supported_images": sum(complete[r["sample_id"]]["all_native_supported"] for r in selected),
                          "pending_visual_review": pending}}
    save_json(work(cfg) / "latest_proposals.json", {k:v for k,v in result.items() if k != "images"})
    return result


def annotation_model_identity():
    """Gắn checkpoint với DB cố định; thay model phải tính lại proposal."""
    import rapidocr_onnxruntime
    path=Path(rapidocr_onnxruntime.__file__).parent/"models/ch_PP-OCRv3_det_infer.onnx"
    return {"name":path.name,"sha256":sha256_file(path)}


def audit_proposals(planned,proposals,cfg=None):
    """Rà mọi bản ghi; tách lỗi hình học khỏi trạng thái đã duyệt GT."""
    cfg=cfg or config()
    by_id={r["sample_id"]:r for r in planned["images"]}
    seen=set(); failures=[]; reasons=Counter(); splits={s:Counter() for s in SPLITS}
    for proposal in proposals["images"]:
        sid=proposal["sample_id"]
        if sid in seen or sid not in by_id:
            raise ValueError("Proposal trùng ID hoặc không thuộc nguồn")
        seen.add(sid);row=by_id[sid]
        objects=proposal["objects"]
        expected_signature=signature({k:proposal[k] for k in ("sample_id","image_sha256","text","objects")})
        if (proposal["image_sha256"]!=row["image_sha256"] or proposal["text"]!=row["text"]
                or proposal["proposal_signature"]!=expected_signature):
            raise ValueError("Proposal khác ảnh/nhãn nguồn hoặc signature")
        reason=proposal.get("error")
        if objects:
            x1,y1,x2,y2=row["bbox"]
            validate_objects(objects,x2-x1,y2-y1)
            if [o["transcription"] for o in objects]!=row_texts(row["text"],row["subset"]):
                raise ValueError("Ngắt dòng không khớp nhãn nguồn")
            if reason or not proposal["all_native_supported"]:
                raise ValueError("Proposal thiếu bằng chứng vẫn chứa crop")
            splits[row["split"]]["geometry_supported"]+=1
        else:
            reason=reason or "missing_geometry"
            reasons[reason]+=1
            splits[row["split"]]["geometry_unresolved"]+=1
            failures.append({"sample_id":sid,"source":row["source"],"text":row["text"],
                             "split":row["split"],"reason":reason,
                             "proposal_signature":proposal["proposal_signature"]})
    if seen!=set(by_id):
        raise ValueError("Chưa rà hết nguồn; không ghi báo cáo toàn bộ")
    result={"proposal_signature":proposals["signature"],"source_images":len(seen),
            "geometry_supported":len(seen)-len(failures),"geometry_unresolved":len(failures),
            "partial_or_fallback_crops":0,"overlapping_output_rows":0,
            "unresolved_reasons":dict(reasons),"splits":{k:dict(v) for k,v in splits.items()},
            "annotation_model":annotation_model_identity(),
            "ground_truth_status":"geometry_checked_not_automatically_human_approved",
            "ready_for_training":False}
    save_json(work(cfg)/"geometry_audit.json",result)
    save_json(work(cfg)/"geometry_review_queue.json",failures)
    return result


def refine_db(sample_ids, planned=None, cfg=None, force=False):
    """Tính lại mẫu được chọn bằng đúng luồng toàn nguồn; giữ box đã duyệt."""
    cfg=cfg or config()
    planned=planned or plan(cfg)
    by_id={r["sample_id"]:r for r in planned["images"]}
    selected=set(sample_ids)
    if selected-set(by_id):
        raise ValueError("Ảnh refine không có trong nguồn")
    info=read_json(work(cfg)/"latest_proposals.json")
    ledger=ROOT/info["ledger"]
    records=read_proposal_ledger(ledger)
    decisions=read_decisions(cfg)
    approved={sid for sid in selected if decisions.get(sid,{}).get("action")=="approve"} if not force else set()
    changed=[{"sample_id":sid,"status":"approved_unchanged"} for sid in sorted(approved)]
    selected-=approved
    if selected:
        with zipfile.ZipFile(ROOT/cfg["source_zip"]) as archive, ledger.open("a",encoding="utf-8") as stream:
            for sid in sorted(selected):
                record=proposal_one(by_id[sid],archive)
                stream.write(json.dumps(record,ensure_ascii=False)+"\n")
                stream.flush()
                records[sid]=record
                changed.append({"sample_id":sid,"status":"refreshed_requires_review"})
    return {"signature":info["signature"],"ledger":info["ledger"],
            "images":[records[r["sample_id"]] for r in planned["images"] if r["sample_id"] in records],
            "refinement":changed}


def record_decision(sample_id, action, reason, reviewer, objects=None, cfg=None):
    cfg = cfg or config()
    if action not in ("approve", "exclude") or not reason.strip() or not reviewer.strip():
        raise ValueError("Cần approve/exclude, người duyệt và lý do")
    info = read_json(work(cfg) / "latest_proposals.json")
    proposal = read_proposal_ledger(ROOT/info["ledger"]).get(sample_id)
    if proposal is None:
        raise ValueError("Ảnh chưa có proposal")
    row = next(r for r in inventory(cfg)["images"] if r["sample_id"] == sample_id)
    approved = objects if objects is not None else proposal["objects"]
    if action == "approve":
        x1,y1,x2,y2=row['bbox']
        validate_objects(approved,x2-x1,y2-y1)
    decision = {"action": action, "reason": reason, "reviewer": reviewer,
                "image_sha256": row["image_sha256"], "proposal_signature": proposal["proposal_signature"],
                "objects": approved if action == "approve" else [],
                "reviewed_utc": datetime.now(timezone.utc).isoformat()}
    decisions = read_decisions(cfg)
    decisions[sample_id] = decision
    save_json(work(cfg) / "decisions.json", decisions)
    return decision


def validate_objects(objects, width, height):
    if not objects or len(objects) not in (1,2):
        raise ValueError("Cần một hoặc hai dòng chữ đã duyệt")
    centres = []
    for obj in objects:
        if set(obj) != {"transcription", "points"}:
            raise ValueError("Schema object DET sai")
        validate_text(obj["transcription"])
        points = validate_quad(obj["points"], width, height)
        centres.append(sum(p[1] for p in points)/4)
    if centres != sorted(centres):
        raise ValueError("Thứ tự dòng chưa từ trên xuống dưới")
    if len(objects) == 2 and intersection_area(objects[0]["points"], objects[1]["points"]) > .1:
        raise ValueError("Hai dòng còn giao nhau")


def review_status(planned=None, cfg=None):
    cfg = cfg or config()
    planned = planned or plan(cfg)
    decisions = read_decisions(cfg)
    ids = {r["sample_id"] for r in planned["images"]}
    if set(decisions)-ids:
        raise ValueError("Quyết định chứa ảnh ngoài nguồn")
    latest_path=work(cfg)/"latest_proposals.json"
    latest=read_proposal_ledger(ROOT/read_json(latest_path)["ledger"]) if latest_path.exists() else {}
    current={sid:d for sid,d in decisions.items() if d["action"]=="exclude" or
             d.get("proposal_signature")==latest.get(sid,{}).get("proposal_signature")}
    counts = Counter(d["action"] for d in current.values())
    return {"source_images": len(ids), "approved": counts["approve"], "excluded": counts["exclude"],
            "stale_approvals":len(decisions)-len(current),
            "pending": len(ids)-len(current), "all_images_decided": len(ids) == len(current),
            'visual_reviewed_images':sum(not d.get('review_kind','visual_review').startswith('automatic') for d in current.values()),
            "ready_for_export": False,
            "ready_for_training": False}


def near_duplicates(planned=None, cfg=None):
    """Rà cả ảnh toàn cảnh và crop; cặp gần vẫn cần đối chiếu trực quan."""
    cfg = cfg or config()
    planned = planned or plan(cfg)
    rows = planned["images"]
    key = signature([(r["sample_id"], r["group_id"]) for r in rows])
    dest = work(cfg) / "near_duplicates.json"
    if dest.exists():
        existing = read_json(dest)
        if existing["signature"] == key:
            return existing
    group = np.array([r["group_id"] for r in rows])
    all_pairs = {}
    for mode, pkey, dkey, threshold in (("full_scene", "full_phash", "full_dhash", 4),
                                        ("plate_crop", "phash", "dhash", 2)):
        p = np.array([r[pkey] for r in rows], dtype=np.uint64)
        d = np.array([r[dkey] for r in rows], dtype=np.uint64)
        for start in range(0, len(rows), 128):
            distance = np.bitwise_count(p[start:start+128,None] ^ p[None,:])
            a,b = np.nonzero(distance <= threshold)
            a += start
            keep = (b > a) & (group[a] != group[b])
            a,b = a[keep],b[keep]
            dd = np.bitwise_count(d[a] ^ d[b])
            keep = dd <= threshold
            for i,j,dh in zip(a[keep],b[keep],dd[keep]):
                left,right = rows[int(i)],rows[int(j)]
                pair_id = signature(sorted((left["sample_id"],right["sample_id"])))[:24]
                record = all_pairs.setdefault(pair_id,{"pair_id":pair_id,"left":left["sample_id"],
                                                       "right":right["sample_id"],"signals":[]})
                record["signals"].append({"mode":mode,"phash_distance":int((int(p[i])^int(p[j])).bit_count()),
                                           "dhash_distance":int(dh)})
        print(f"Đã rà near-duplicate: {mode}",flush=True)
    result = {"signature":key,"pairs":list(all_pairs.values()),
              "summary":{"suspect_pairs":len(all_pairs),"status":"visual_review_required",
                         "note":"Hash gần không xác nhận cùng xe; không tự xoá hoặc sửa nhãn."}}
    save_json(dest,result)
    return result


def export_gate(planned=None, cfg=None):
    cfg = cfg or config()
    planned = planned or plan(cfg)
    status = review_status(planned,cfg)
    problems = []
    try:
        from .vnlp_selection import verify_automatic_evidence
        verify_automatic_evidence(cfg)
    except (ValueError,KeyError,FileNotFoundError) as error:
        problems.append('Bằng chứng chọn ảnh chưa hợp lệ: '+str(error))
    if status["pending"]:
        problems.append(f"Còn {status['pending']} ảnh chưa có quyết định duyệt")
    decisions = read_decisions(cfg)
    if any(d['action']=='approve' for d in decisions.values()):
        info_path=work(cfg)/'latest_proposals.json'
        if not info_path.exists():
            problems.append('Thiếu checkpoint proposal đã dùng khi duyệt')
        else:
            info=read_json(info_path)
            latest=read_proposal_ledger(ROOT/info['ledger'])
            stale=[sid for sid,d in decisions.items() if d['action']=='approve' and
                   d['proposal_signature'] != latest.get(sid,{}).get('proposal_signature')]
            if stale:
                problems.append(f'Proposal đã thay đổi sau duyệt: {len(stale)} ảnh cần xem lại')
            status['stale_approvals']=len(stale)
    approved = [r for r in planned["images"] if decisions.get(r["sample_id"],{}).get("action") == "approve"]
    for split in SPLITS:
        count = len({r["group_id"] for r in approved if r["split"] == split})
        if count < cfg["minimum_export_groups"][split]:
            problems.append(f"{split}: mới có {count} nhóm đã duyệt, chưa đạt mức tối thiểu")
    near_path = work(cfg)/"near_duplicates.json"
    if not near_path.exists():
        problems.append("Chưa rà near-duplicate toàn nguồn")
    else:
        near = read_json(near_path)
        expected = signature([(r["sample_id"],r["group_id"]) for r in planned["images"]])
        if near["signature"] != expected:
            problems.append("Nhóm nguồn thay đổi; phải rà near-duplicate lại")
        else:
            reviewed_path = work(cfg)/"near_reviews.json"
            reviewed = read_json(reviewed_path) if reviewed_path.exists() else {}
            by_id = {r["sample_id"]:r for r in planned["images"]}
            unresolved = []
            for pair in near["pairs"]:
                a,b = by_id[pair["left"]],by_id[pair["right"]]
                if a["split"] == b["split"]:
                    continue
                if any(decisions.get(r["sample_id"],{}).get("action") == "exclude" for r in (a,b)):
                    continue
                review = reviewed.get(pair["pair_id"],{})
                valid = (review.get("decision") == "different_families" and review.get("reason")
                         and review.get("reviewer") and review.get("left_sha256") == a["image_sha256"]
                         and review.get("right_sha256") == b["image_sha256"])
                if not valid:
                    unresolved.append(pair["pair_id"])
            if unresolved:
                problems.append(f"Còn {len(unresolved)} cặp nghi cùng nguồn nằm khác split chưa duyệt")
    status.update({"ready_for_export":not problems,"problems":problems})
    return status


def record_near_review(pair_id, decision, reason, reviewer, cfg=None):
    cfg = cfg or config()
    if decision not in ("same_family","different_families") or not reason.strip() or not reviewer.strip():
        raise ValueError("Cần quyết định, lý do và người duyệt")
    pair = next(p for p in read_json(work(cfg)/"near_duplicates.json")["pairs"] if p["pair_id"] == pair_id)
    by_id = {r["sample_id"]:r for r in plan(cfg)["images"]}
    a,b = by_id[pair["left"]],by_id[pair["right"]]
    dest = work(cfg)/"near_reviews.json"
    reviews = read_json(dest) if dest.exists() else {}
    reviews[pair_id] = {"decision":decision,"reason":reason,"reviewer":reviewer,
                        "left":a["sample_id"],"right":b["sample_id"],
                        "left_sha256":a["image_sha256"],"right_sha256":b["image_sha256"],
                        "labels":[a["text"],b["text"]]}
    save_json(dest,reviews)
    return reviews[pair_id]


def export_dataset(cfg=None,pixel_cache=None):
    """Chỉ xuất bản đã duyệt; không biến draft thành dataset train hợp lệ."""
    cfg = cfg or config()
    planned = plan(cfg)
    gate = export_gate(planned,cfg)
    if not gate["ready_for_export"]:
        raise ValueError("Chưa được xuất dataset: " + "; ".join(gate["problems"]))
    destination = (ROOT/cfg["destination"]).resolve()
    allowed = (ROOT/"data/prepared").resolve()
    if not destination.is_relative_to(allowed) or destination == allowed:
        raise ValueError("Đích mới phải nằm trong data/prepared; không ghi đè v2")
    if destination.exists():
        raise FileExistsError("Đích đã tồn tại; kiểm bản hiện có, không tự ghi đè")
    decisions = read_decisions(cfg)
    info = read_json(work(cfg)/"latest_proposals.json")
    proposals = {r["sample_id"]:r for r in
                 (json.loads(line) for line in (ROOT/info["ledger"]).read_text(encoding="utf-8").splitlines())}
    selected = [r for r in planned["images"] if decisions[r["sample_id"]]["action"] == "approve"]
    cached={}
    if pixel_cache is not None:
        pixel_cache=Path(pixel_cache).resolve()
        cache_records=pixel_cache/'samples.jsonl'
        if cache_records.is_file():
            cached={r['sample_id']:r for r in map(json.loads,cache_records.read_text(encoding='utf-8').splitlines())}
    for row in selected:
        decision = decisions[row["sample_id"]]
        proposal = proposals.get(row["sample_id"])
        if not proposal or decision["proposal_signature"] != proposal["proposal_signature"]:
            raise ValueError("Proposal đã thay đổi sau duyệt: " + row["source"])
        x1,y1,x2,y2=row['bbox']
        validate_objects(decision["objects"],x2-x1,y2-y1)
    destination.parent.mkdir(parents=True,exist_ok=True)
    from uuid import uuid4
    staging = destination.with_name(destination.name+".partial_"+uuid4().hex[:8])
    records=[]
    with zipfile.ZipFile(ROOT/cfg["source_zip"]) as archive:
        for split in SPLITS:
            det_lines,rec_lines=[],[]
            for branch in ("det","rec"):
                (staging/split/branch/"images").mkdir(parents=True,exist_ok=True)
            rec_index=0
            for det_index,row in enumerate(sorted((r for r in selected if r["split"]==split),key=lambda r:r["sample_id"])):
                decision=decisions[row["sample_id"]]
                old=cached.get(row['sample_id'])
                reusable=old and all(old[k]==row[k] for k in ('source','image_sha256','bbox')) and old['objects']==decision['objects']
                def cache_bytes(name):
                    path=(pixel_cache/name).resolve()
                    if not path.is_relative_to(pixel_cache):raise ValueError('Cache pixel vượt thư mục')
                    return path.read_bytes()
                # Cache chỉ tái dùng pixel; split/nhãn/recipe luôn dựng lại và kiểm từ ZIP.
                image=None if reusable else Image.fromarray(read_plate(row,archive))
                det_rel=f"{split}/det/images/det_{det_index:05d}.jpg"
                (staging/det_rel).write_bytes(cache_bytes(old['det_image']) if reusable else encoded_jpeg(image))
                det_lines.append(f"images/det_{det_index:05d}.jpg\t"+json.dumps(decision["objects"],ensure_ascii=False))
                rec_names=[]
                for line_index,obj in enumerate(decision["objects"]):
                    rec_rel=f"{split}/rec/images/rec_{rec_index:06d}.jpg"
                    payload=(cache_bytes(old['rec_images'][line_index]) if reusable else
                             encoded_jpeg(rectify_crop(image,obj['points'],preserve_text_order=True)))
                    (staging/rec_rel).write_bytes(payload)
                    rec_lines.append(f"images/rec_{rec_index:06d}.jpg\t{obj['transcription']}")
                    rec_names.append(rec_rel)
                    rec_index+=1
                records.append({**row,"det_image":det_rel,"rec_images":rec_names,"objects":decision["objects"],
                                "review":decision})
            for branch,lines in (("det",det_lines),("rec",rec_lines)):
                (staging/split/branch/f"{branch}_labels.txt").write_text("\n".join(lines)+("\n" if lines else ""),encoding="utf-8")
    with (staging/"samples.jsonl").open("w",encoding="utf-8") as stream:
        for r in records:
            stream.write(json.dumps(r,ensure_ascii=False)+"\n")
    save_json(staging/"review_decisions.json",decisions)
    source_review_snapshot=read_json(ROOT/cfg["source_reviews"])
    save_json(staging/"source_reviews.json",source_review_snapshot)
    automatic=any(d.get('review_kind','').startswith('automatic') for d in decisions.values())
    if automatic:
        receipt=read_json(work(cfg)/'latest_curation.json')
        save_json(staging/'curation_receipt.json',receipt)
        # Bằng chứng kèm cả ảnh bị loại; bàn giao không chứa pixel ảnh bị loại.
        (staging/'curation_evidence.jsonl').write_bytes((ROOT/receipt['journal']).read_bytes())
        save_json(staging/'selection_summary.json',read_json(work(cfg)/'selection_summary.json'))
        save_json(staging/'repair_guard.json',read_json(work(cfg)/'repair_guard.json'))
        save_json(staging/'family_anchors.json',read_json(work(cfg)/'family_anchors.json'))
    if (work(cfg)/'grouping_links.json').exists():
        save_json(staging/'grouping_links.json',read_json(work(cfg)/'grouping_links.json'))
    if automatic:
        save_json(staging/'pixel_inventory.json',read_json(work(cfg)/'selection_pixels.json'))
        if (work(cfg)/'pixel_conflicts.json').exists():
            save_json(staging/'pixel_conflicts.json',read_json(work(cfg)/'pixel_conflicts.json'))
    for name in ('visual_reviews.json','visual_audit_sample.json','visual_audit_pages.json',
                 'visual_page_decisions.json','visual_retained_sample.json','visual_retained_decisions.json',
                 'visual_notebook_sample.json'):
        if (work(cfg)/name).is_file():
            save_json(staging/name,read_json(work(cfg)/name))
    (staging/'verify_handoff.py').write_bytes(Path(__file__).with_name('verify_handoff.py').read_bytes())
    (staging/'README.md').write_text(
        '# VNLP đã chuẩn hoá DET/REC\n\n'
        'Các tập nằm trong `train`, `val`, `test`; ảnh DET là toàn biển, box ôm từng dòng, REC là dòng đã nắn.\n\n'
        'Kiểm bàn giao bằng Python chuẩn: `python verify_handoff.py`. Số ảnh và fingerprint xem `manifest.json`.\n\n'
        'Ảnh bị loại không nằm trong các thư mục ảnh. Lý do có trong `review_decisions.json`; '
        'bằng chứng tự động và giới hạn chọn mẫu có trong `selection_summary.json`, `curation_receipt.json`. '
        'Không phải tất cả ảnh đều được duyệt thủ công.\n\n'
        'Dữ liệu chủ yếu từ trung tâm đăng kiểm; không coi là mẫu đại diện mọi camera giao thông. '
        'Đây là tập đã lọc theo khả năng xác minh nhãn và chất lượng crop.\n\n'
        'Lượt mới cần train lại cả bảy OCR trên train, chọn checkpoint bằng val, chỉ đo cuối trên test. '
        'VietLPR_v1 là kiến trúc trước đây tên VietLPR_v2. Giữ YOLO26n-OBB đã chốt. '
        'Không dùng config/fingerprint v2 cũ hoặc trọng số đã học tập test VNLP để tuyên bố kết quả mới độc lập. '
        'Kiểm độ dài nhãn trước khi tạo head; không cắt nhãn cho vừa model.\n',encoding='utf-8')
    files={p.relative_to(staging).as_posix():sha256_file(p) for p in sorted(staging.rglob("*")) if p.is_file()}
    actual_summary={split:{"groups":len({r["group_id"] for r in records if r["split"]==split}),
                           'source_photos':len({r['image_sha256'] for r in records if r['split']==split}),
                           'plate_strings':len({r['text'] for r in records if r['split']==split}),
                           "det_images":sum(r["split"]==split for r in records),
                           "rec_images":sum(len(r["rec_images"]) for r in records if r["split"]==split)}
                    for split in SPLITS}
    manifest={"schema":1,"dataset_name":cfg["dataset_name"],"source_sha256":cfg["source_sha256"],
              "config":cfg,"split_summary":actual_summary,"files":files,
              "source_reviews_signature":signature(source_review_snapshot),
              "decisions_signature":signature(decisions),
              "content_fingerprint":signature(files),"review_status":"selected_images_checked",
              'review_scope':'automatic source corroboration and explicitly recorded visual reviews; not all images manually inspected',
              "excluded_images":sum(d["action"]=="exclude" for d in decisions.values()),
              'review_methods':dict(Counter(d.get('review_kind','visual_review') for d in decisions.values())),
              'label_statistics':{
                  'maximum_plate_length':max((len(r['text']) for r in records),default=0),
                  'maximum_rec_length':max((len(o['transcription']) for r in records for o in r['objects']),default=0),
                  'characters':''.join(sorted({c for r in records for c in r['text']})),
                  'plate_lengths':dict(Counter(len(r['text']) for r in records)),
                  'source_subsets':dict(Counter(r['subset'] for r in records))},
              "created_utc":datetime.now(timezone.utc).isoformat()}
    save_json(staging/"manifest.json",manifest)
    validate_prepared(staging,cfg,verify_rec=True)
    staging.rename(destination)
    return destination


def validate_prepared(destination=None,cfg=None,verify_rec=True):
    cfg=cfg or config()
    destination=Path(destination or ROOT/cfg["destination"])
    manifest=read_json(destination/"manifest.json")
    if (manifest["source_sha256"] != cfg["source_sha256"] or manifest["config"] != cfg
            or manifest["review_status"] != "selected_images_checked"):
        raise ValueError("Manifest chưa chốt đúng nguồn/duyệt")
    if signature(read_json(destination/"review_decisions.json")) != manifest["decisions_signature"]:
        raise ValueError("Snapshot quyết định duyệt không khớp")
    decisions=read_json(destination/'review_decisions.json')
    if any(d.get('review_kind','').startswith('automatic') for d in decisions.values()):
        receipt=read_json(destination/'curation_receipt.json')
        evidence={r['sample_id']:r for r in map(json.loads,(destination/'curation_evidence.jsonl').read_text(encoding='utf-8').splitlines())}
        guard=read_json(destination/'repair_guard.json')
        from .vnlp_selection import label_evidence_flags,distinct_photo_anchors
        anchors=read_json(destination/'family_anchors.json')
        conflicts=read_json(destination/'pixel_conflicts.json').get('samples',{}) if (destination/'pixel_conflicts.json').exists() else {}
        if guard['curation_signature']!=receipt['signature']:raise ValueError('Kiểm nét chữ thuộc lượt khác')
        for sid,d in decisions.items():
            if d.get('review_kind','').startswith('automatic') and (
                    d['curation_signature']!=receipt['signature'] or sid not in evidence or
                    d['evidence_sha256']!=signature(evidence[sid]) or d['image_sha256']!=evidence[sid]['image_sha256']):
                raise ValueError('Bằng chứng đi kèm không khớp quyết định')
            if d['action']=='approve' and d.get('review_kind','').startswith('automatic') and d['objects']!=evidence[sid]['objects']:
                raise ValueError('Crop thành phẩm khác bằng chứng đối chiếu')
            if d['action']=='approve' and not guard['samples'].get(sid,False):
                raise ValueError('Crop không qua kiểm đầy đủ nét chữ')
            if d['action']=='approve' and sid in conflicts:raise ValueError('Đã giữ ảnh có nhãn mâu thuẫn')
            if d['action']=='approve' and d.get('review_kind')=='automatic_source_corroboration':
                flags=label_evidence_flags(evidence[sid],receipt['policy'])
                if d['evidence_kind']=='two_crop_views' and not flags[0]:
                    raise ValueError('Nhãn không khớp hai crop đối chiếu')
                if d['evidence_kind']=='distinct_source_photos':
                    photos={r['sample_id']:r for r in anchors['anchors'][evidence[sid]['text']]}
                    supporting=d['supporting_samples']
                    if (not flags[1] or len(distinct_photo_anchors(supporting,photos))<receipt['policy']['family_minimum_distinct_photos']
                            or any(evidence[s]['text']!=evidence[sid]['text'] or
                                   not label_evidence_flags(evidence[s],receipt['policy'])[2] for s in supporting)):
                        raise ValueError('Không đủ ảnh nguồn đối chiếu nhãn cùng biển')
    if (signature(read_json(destination/"source_reviews.json")) != manifest["source_reviews_signature"]
            or signature(read_json(ROOT/cfg["source_reviews"])) != manifest["source_reviews_signature"]):
        raise ValueError("Quyết định nguồn khác bản dataset đã xuất")
    files={p.relative_to(destination).as_posix():sha256_file(p) for p in sorted(destination.rglob("*"))
           if p.is_file() and p.name != "manifest.json"}
    if files != manifest["files"] or signature(files) != manifest["content_fingerprint"]:
        raise ValueError("File dataset thay đổi hoặc thiếu/thừa")
    dataset=Dataset.read(destination)
    records=[json.loads(line) for line in (destination/"samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert_no_leak(records)
    det_seen,rec_seen=set(),set()
    pixel_locations=defaultdict(set)
    for name in (*dataset.det,*dataset.rec):
        with Image.open(destination/name) as im:
            im.load();rgb=im.convert("RGB")
            digest=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            pixel_locations[digest].add(name.split("/")[0])
    if any(len(s)>1 for s in pixel_locations.values()):
        raise ValueError("Còn ảnh DET/REC trùng pixel khác split")
    archive=zipfile.ZipFile(ROOT/cfg["source_zip"]) if verify_rec else None
    try:
        for row in records:
            det=row["det_image"]
            if det in det_seen or det not in dataset.det or dataset.det[det] != row["objects"]:
                raise ValueError("Liên kết DET thiếu/lặp/sai annotation")
            det_seen.add(det)
            with Image.open(destination/det) as im:
                validate_objects(row["objects"],im.width,im.height)
            if len(row["rec_images"]) != len(row["objects"]):
                raise ValueError("Số REC không khớp số dòng DET")
            source=Image.fromarray(read_plate(row,archive)) if archive else None
            if source is not None and (destination/det).read_bytes()!=encoded_jpeg(source):
                raise ValueError('Không tái tạo đúng DET từ nguồn đã duyệt')
            for rec,obj in zip(row["rec_images"],row["objects"]):
                if rec in rec_seen or dataset.rec.get(rec) != obj["transcription"] or rec.split("/")[0] != det.split("/")[0]:
                    raise ValueError("Liên kết REC sai/lặp/vượt split")
                rec_seen.add(rec)
                if source is not None:
                    expected=encoded_jpeg(rectify_crop(source,obj["points"],preserve_text_order=True))
                    if (destination/rec).read_bytes() != expected:
                        raise ValueError("Không tái tạo đúng REC từ nguồn đã duyệt")
    finally:
        if archive:
            archive.close()
    if det_seen != set(dataset.det) or rec_seen != set(dataset.rec):
        raise ValueError("Recipe không phủ đủ ảnh/nhãn")
    actual_images={p for p in files if p.lower().endswith('.jpg')}
    if actual_images != det_seen|rec_seen:
        raise ValueError("Ảnh mồ côi trong dataset")
    return {"technical_ready":True,"det_images":len(det_seen),"rec_images":len(rec_seen),
            "cross_split_identity_conflicts":0,"cross_split_pixel_conflicts":0,
            "det_reproduced":verify_rec,"rec_reproduced":verify_rec,
            "content_fingerprint":manifest["content_fingerprint"]}


def package(cfg=None):
    cfg=cfg or config()
    validate_prepared(cfg=cfg,verify_rec=True)
    root=ROOT/cfg["destination"]
    destination=root.with_suffix(".zip")
    if destination.exists():
        return validate_package(destination,cfg)
    temporary=destination.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(root.rglob('*')):
            if p.is_file():
                archive.write(p,root.name+'/'+p.relative_to(root).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP đầu ra lỗi CRC")
    temporary.replace(destination)
    return validate_package(destination,cfg)


def validate_package(path,cfg=None):
    cfg=cfg or config()
    root=ROOT/cfg["destination"]
    manifest=read_json(root/"manifest.json")
    expected={root.name+'/'+name:digest for name,digest in manifest['files'].items()}
    expected[root.name+'/manifest.json']=sha256_file(root/'manifest.json')
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(expected) or archive.testzip() is not None:
            raise ValueError("ZIP khác danh sách dataset hoặc lỗi CRC")
        for name,digest in expected.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("ZIP không chứa đúng byte dataset: "+name)
    path=Path(path)
    return {"zip":str(path),"bytes":path.stat().st_size,"sha256":sha256_file(path),
            "content_fingerprint":manifest['content_fingerprint']}


def main():
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("inventory","plan","propose","near","status","export","validate","package"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    args=parser.parse_args();cfg=config(args.config)
    if args.action=="inventory": result=inventory(cfg)["summary"]
    elif args.action=="plan": result=plan(cfg)["summary"]
    elif args.action=="propose": result=propose_all(cfg=cfg)["summary"]
    elif args.action=="near": result=near_duplicates(cfg=cfg)["summary"]
    elif args.action=="status": result=export_gate(cfg=cfg)
    elif args.action=="export": result={"dataset":str(export_dataset(cfg))}
    elif args.action=="validate": result=validate_prepared(cfg=cfg)
    else: result=package(cfg)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
