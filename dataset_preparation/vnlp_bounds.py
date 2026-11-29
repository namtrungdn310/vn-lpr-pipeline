"""Tìm dòng trong toàn biển; không dùng nửa ảnh cố định làm annotation."""

from functools import lru_cache

import cv2
import numpy as np

from .geometry import intersection_area, validate_quad


REVISION = "whole-plate-db-glyph-rows-2"


def ordered_quad(points):
    p = np.asarray(points, np.float32).reshape(4, 2)
    centre = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1]-centre[1], p[:, 0]-centre[0]))]
    p = np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)
    return p


@lru_cache(maxsize=1)
def detector():
    """DB chung cố định; không dùng các model đang được xếp hạng để chọn ảnh."""
    from pathlib import Path
    import rapidocr_onnxruntime
    import onnxruntime as ort
    from rapidocr_onnxruntime.ch_ppocr_v3_det.text_detect import TextDetector
    from rapidocr_onnxruntime.ch_ppocr_v3_det.utils import create_operators, DBPostProcess

    path = Path(rapidocr_onnxruntime.__file__).parent/"models/ch_PP-OCRv3_det_infer.onnx"
    # Bản RapidOCR này bỏ qua tham số num_threads; tạo session có giới hạn thật.
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    options.add_session_config_entry("session.inter_op.allow_spinning","0")
    session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
    result=TextDetector.__new__(TextDetector)
    result.preprocess_op=create_operators({
        "DetResizeForTest":{"limit_side_len":512,"limit_type":"max"},
        "NormalizeImage":{"std":[.229,.224,.225],"mean":[.485,.456,.406],
                          "scale":"1./255.","order":"hwc"},
        "ToCHWImage":None,"KeepKeys":{"keep_keys":["image","shape"]}})
    result.postprocess_op=DBPostProcess(thresh=.3,box_thresh=.35,max_candidates=1000,
                                       unclip_ratio=1.25,use_dilation=True,score_mode="fast")
    name=session.get_inputs()[0].name
    result.infer=lambda tensor:session.run(None,{name:tensor})
    return result


def analysis_plate(rgb):
    h, w = rgb.shape[:2]
    frame = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    found = False
    pw = max(np.linalg.norm(frame[1]-frame[0]), np.linalg.norm(frame[2]-frame[3]))
    ph = max(np.linalg.norm(frame[3]-frame[0]), np.linalg.norm(frame[2]-frame[1]))
    scale = min(4., 480/max(pw,ph))
    aw, ah = max(16,round(pw*scale)), max(16,round(ph*scale))
    grid = np.float32([[0,0],[aw-1,0],[aw-1,ah-1],[0,ah-1]])
    matrix = cv2.getPerspectiveTransform(frame, grid)
    analysis = cv2.warpPerspective(rgb, matrix, (aw,ah), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
    return analysis, np.linalg.inv(matrix), frame, found


def line_candidates(rgb, count):
    """Tìm dòng bằng DB trên toàn mặt biển, có lề để giữ chữ sát mép."""
    h,w = rgb.shape[:2]
    pad = 24
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    padded = cv2.copyMakeBorder(bgr,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=(190,190,190))
    boxes, _ = detector()(padded)
    if boxes is None:
        return [], "no_text_lines"
    valid = []
    for box in boxes:
        q = ordered_quad(box-pad)
        width = (np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2
        height = (np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
        cx,cy = q.mean(axis=0)
        if width < .25*w or height < .10*h or height > (.95 if count==1 else .68)*h:
            continue
        if not .1*w < cx < .9*w or not .05*h < cy < .95*h:
            continue
        valid.append(q)
    if len(valid) != count:
        return [], "text_line_count_mismatch"
    valid.sort(key=lambda q:float(q[:,1].mean()))
    if count==2:
        if valid[1][:,1].mean()-valid[0][:,1].mean() < .16*h:
            return [], "text_lines_not_separated"
        if intersection_area(valid[0].tolist(), valid[1].tolist()) > .01*w*h:
            return [], "detected_lines_overlap"
    return valid, "located"


def _tight_line(rgb, seed, text, neighbours, vertical_expansion, horizontal_expansion):
    """Fit khung chữ nhật theo nét chữ trong dòng đã định vị; giữ lề nhỏ."""
    h,w = rgb.shape[:2]
    p = np.asarray(seed,np.float32)
    pw = max(np.linalg.norm(p[1]-p[0]),np.linalg.norm(p[2]-p[3]))
    ph = max(np.linalg.norm(p[3]-p[0]),np.linalg.norm(p[2]-p[1]))
    # Mở vùng phân tích; không dùng trực tiếp vùng DB rộng làm nhãn cuối.
    centre = p.mean(axis=0)
    horizontal=((p[1]+p[2])-(p[0]+p[3]))/4*horizontal_expansion
    vertical=((p[2]+p[3])-(p[0]+p[1]))/4*vertical_expansion
    expanded=np.float32([centre-horizontal-vertical,centre+horizontal-vertical,
                         centre+horizontal+vertical,centre-horizontal+vertical])
    sw,sh = max(8,round(pw*horizontal_expansion)),max(8,round(ph*vertical_expansion))
    grid = np.float32([[0,0],[sw-1,0],[sw-1,sh-1],[0,sh-1]])
    matrix = cv2.getPerspectiveTransform(np.float32(expanded),grid)
    crop = cv2.warpPerspective(rgb,matrix,(sw,sh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    kh = max(3,round(sh*.36)//2*2+1)
    contrast = cv2.subtract(cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((kh,kh),np.uint8)),gray)
    threshold,_ = cv2.threshold(contrast,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    ownership=np.ones((h,w),np.uint8)
    if neighbours:
        yy,xx=np.mgrid[:h,:w]
        def distance(q):
            left=(q[0]+q[3])/2;right=(q[1]+q[2])/2
            slope=(right[1]-left[1])/max(1.,right[0]-left[0])
            return np.abs(yy-(slope*(xx-left[0])+left[1]))
        own_distance=distance(p)
        for other in neighbours:
            ownership&=(own_distance<distance(np.asarray(other))).astype(np.uint8)
    owned=cv2.warpPerspective(ownership,matrix,(sw,sh),flags=cv2.INTER_NEAREST)
    variants = []
    for factor in (.65,.85,1.05):
        mask = (contrast>max(5.,threshold*factor)).astype(np.uint8)*owned
        n,labels,stats,centres = cv2.connectedComponentsWithStats(mask,8)
        components=[]
        for number,(x,y,cw,ch,area) in enumerate(stats[1:],1):
            if not .40*sh < ch < .97*sh or not .025*sh < cw < 1.25*sh:
                continue
            if area < .012*sh*sh or not .18*sh < centres[number][1] < .82*sh:
                continue
            if y==0 or y+ch>=sh or x==0 or x+cw>=sw:
                continue
            components.append((number,x,y,cw,ch,area))
        if not components:
            continue
        mh = np.median([c[4] for c in components])
        components=[c for c in components if c[4]>.67*mh]
        variants.append((abs(len(components)-len(text)),abs(factor-.85),components,labels))
    if not variants:
        return None, {"status":"uncertain","reason":"no_complete_glyphs"}
    mismatch,_,components,labels = min(variants,key=lambda item:item[:2])
    if mismatch:
        return None, {"status":"uncertain","reason":"glyph_count_mismatch",
                      "component_count":len(components),"expected_characters":len(text)}
    components.sort(key=lambda c:c[1])
    x1=min(c[1] for c in components);x2=max(c[1]+c[3]-1 for c in components)
    y1=min(c[2] for c in components);y2=max(c[2]+c[4]-1 for c in components)
    heights=[c[4] for c in components]
    gaps=[b[1]-(a[1]+a[3]) for a,b in zip(components,components[1:])]
    if (x2-x1 < .48*sw or np.std(heights)/np.mean(heights)>.22
            or (gaps and max(gaps)>.95*np.median(heights))):
        return None,{"status":"uncertain","reason":"incomplete_or_unstable_glyph_run"}
    # Lề tương đương khoảng một pixel gốc, tránh cắt nét do nội suy.
    pad=max(2., .025*np.median(heights))
    q=np.float32([[x1-pad,y1-pad],[x2+pad,y1-pad],[x2+pad,y2+pad],[x1-pad,y2+pad]])
    mapped=cv2.perspectiveTransform(q[None],np.linalg.inv(matrix))[0]
    ink=np.isin(labels,[c[0] for c in components]).astype(np.uint8)
    yy,xx=np.where(ink)
    hull=cv2.convexHull(np.float32(np.column_stack([xx,yy])))
    ink_hull=cv2.perspectiveTransform(hull,np.linalg.inv(matrix)).reshape(-1,2)
    return mapped,{"status":"supported","reason":"located_complete_glyph_run",
                   "component_count":len(components),"expected_characters":len(text),
                   "ink_hull":ink_hull.tolist(),
                   "analysis_bounds":[int(x1),int(y1),int(x2),int(y2)]}


def tight_line(rgb,seed,text,neighbours=()):
    for horizontal in (1.10,1.30):
        for vertical in (1.18,1.42):
            points,detail=_tight_line(rgb,seed,text,neighbours,vertical,horizontal)
            if points is not None:
                detail["vertical_expansion"]=vertical
                detail["horizontal_expansion"]=horizontal
                return points,detail
    return None,detail


def locate_rows(rgb, texts):
    """Không đủ bằng chứng thì trả objects rỗng, không dựng crop giả."""
    analysis,inverse,frame,found = analysis_plate(rgb)
    seeds,reason=line_candidates(analysis,len(texts))
    info={"method":REVISION,"plate_frame":frame.tolist(),"frame_detected":found,
          "diagnostics":[],"objects":[],"all_native_supported":False}
    if not seeds:
        info["error"]=reason
        return info
    objects=[]
    h,w=rgb.shape[:2]
    for i,(seed,text) in enumerate(zip(seeds,texts)):
        q,detail=tight_line(analysis,seed,text,[s for j,s in enumerate(seeds) if j!=i])
        info["diagnostics"].append(detail)
        if q is None:
            info["error"]=detail["reason"]
            return info
        native=cv2.perspectiveTransform(np.float32([q]),inverse)[0]
        native=np.clip(native,[0,0],[w-1,h-1])
        ink=cv2.perspectiveTransform(np.float32([detail["ink_hull"]]),inverse)[0]
        if any(cv2.pointPolygonTest(np.float32(native),(float(x),float(y)),True)<-.25 for x,y in ink):
            info["error"]="selected_ink_outside_output"
            return info
        objects.append({"transcription":text,"points":validate_quad(native.tolist(),w,h)})
    if len(objects)==2 and intersection_area(objects[0]["points"],objects[1]["points"])>.1:
        info["error"]="fitted_lines_overlap"
        return info
    info["objects"]=objects
    info["all_native_supported"]=True
    return info

