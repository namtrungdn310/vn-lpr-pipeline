"""Image-only plate row proposals; no labels, filenames or province lookups."""
import cv2
import numpy as np


def propose_rows(pixels):
    h,w=pixels.shape[:2]
    if h<16 or w/h>3.2:return [pixels]
    gray=cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY)
    _,ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    if np.mean(ink>0)>.5:ink=255-ink
    margin=max(1,round(w*.06));ink=ink[:,margin:w-margin]
    count,labels,stats,_=cv2.connectedComponentsWithStats(ink);clean=np.zeros_like(ink);centers=[]
    for i in range(1,count):
        x,y,bw,bh,area=stats[i]
        if .12*h<=bh<=.7*h and .015*w<=bw<=.35*w and area>=max(3,h*w*.0007):
            clean[labels==i]=1;centers.append(y+bh/2)
    projection=np.convolve(clean.sum(1).astype(float),np.ones(3)/3,mode='same')
    lo,hi=round(.3*h),round(.7*h)
    if hi<=lo:return [pixels]
    split=lo+int(np.argmin(projection[lo:hi]));top,bottom=projection[:split],projection[split:]
    confident=(sum(c<split for c in centers)>=2 and sum(c>=split for c in centers)>=2
        and min(top.max(initial=0),bottom.max(initial=0))>0
        and projection[split]<=.5*min(top.max(),bottom.max()))
    if not confident:
        if w/h>=1.6:return [pixels]
        raw=np.convolve((ink>0).sum(1).astype(float),np.ones(3)/3,mode='same')
        lo,hi=round(.35*h),round(.65*h);split=lo+int(np.argmin(raw[lo:hi]))
        upper,lower=raw[round(.12*h):round(.42*h)],raw[round(.58*h):round(.88*h)]
        if not len(upper) or not len(lower) or min(upper.max(),lower.max())<=0 or raw[split]>.8*min(upper.max(),lower.max()):return [pixels]
    return [pixels[:split],pixels[split:]]
