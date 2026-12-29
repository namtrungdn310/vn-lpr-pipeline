"""Image-only row unwrapping for horizontal CTC; shared by train and inference."""

import cv2
import numpy as np


def unwrap_rows(pixels):
    h,w=pixels.shape[:2]
    if h<16 or w/h>3.2:
        return pixels
    gray=cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY)
    _,ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    # Text is assumed to be the less frequent polarity within the plate.
    if np.mean(ink>0)>.5:ink=255-ink
    margin=max(1,round(w*.06))
    ink=ink[:,margin:w-margin]
    n,labels,stats,_=cv2.connectedComponentsWithStats(ink)
    clean=np.zeros_like(ink)
    centers=[]
    for i in range(1,n):
        x,y,bw,bh,area=stats[i]
        if .12*h<=bh<=.7*h and .015*w<=bw<=.35*w and area>=max(3,h*w*.0007):
            clean[labels==i]=1
            centers.append(y+bh/2)
    projection=clean.sum(1).astype(float)
    lo,hi=round(.3*h),round(.7*h)
    if hi<=lo:return pixels
    smooth=np.convolve(projection,np.ones(3)/3,mode="same")
    split=lo+int(np.argmin(smooth[lo:hi]))
    top,bottom=smooth[:split],smooth[split:]
    confident = not (sum(c<split for c in centers)<2 or sum(c>=split for c in centers)<2
            or min(top.max(initial=0),bottom.max(initial=0))<=0
            or smooth[split]>.5*min(top.max(),bottom.max()))
    if not confident:
        if w/h>=1.6:return pixels
        # Square motorcycle plates often have a border connecting characters,
        # so connected-component filtering alone can erase a complete row.
        raw=(ink>0).sum(1).astype(float)
        raw=np.convolve(raw,np.ones(3)/3,mode="same")
        lo,hi=round(.35*h),round(.65*h)
        split=lo+int(np.argmin(raw[lo:hi]))
        upper=raw[round(.12*h):round(.42*h)]
        lower=raw[round(.58*h):round(.88*h)]
        if not len(upper) or not len(lower) or min(upper.max(),lower.max())<=0:
            return pixels
        if raw[split]>.8*min(upper.max(),lower.max()):return pixels
    first,second=pixels[:split],pixels[split:]
    height=max(first.shape[0],second.shape[0])
    strips=[cv2.resize(p,(max(1,round(p.shape[1]*height/p.shape[0])),height)) for p in (first,second)]
    gap=np.full((height,max(1,height//10),3),np.median(pixels.reshape(-1,3),axis=0),dtype=np.uint8)
    return np.concatenate([strips[0],gap,strips[1]],axis=1)


def lprnet_input(pixels,variant):
    if variant.get("preprocessing")=="image_only_rows_v1":
        pixels=unwrap_rows(pixels)
    data=cv2.resize(pixels,(94,24)).astype(np.float32)
    return np.ascontiguousarray(((data-127.5)/128).transpose(2,0,1)[None])
