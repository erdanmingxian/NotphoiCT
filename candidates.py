"""Experimental 2D CT candidate proposals, NOT a trained nodule detector.

No nodule-level ground truth is available in the supplied dataset. Boxes are
image-processing proposals; there is no sensitivity, mAP, or nodule confidence
claim. Whole-image Normal/Benign/Malignant labels must not be copied to boxes.
"""
from pathlib import Path
import math
import numpy as np
from PIL import Image,ImageOps
from scipy import ndimage
from features import otsu_threshold

METHOD='experimental_2d_log_candidates_v1'
LIMITATIONS=[
    'Khung là vùng nghi ngờ từ xử lý ảnh, chưa được xác nhận là nốt phổi.',
    'Có thể nhầm mạch máu, bỏ sót nốt sát màng phổi, nốt kính mờ hoặc tổn thương lớn.',
    'Chưa có tọa độ chuẩn để đánh giá độ nhạy, IoU hoặc mAP.',
    'Không gán nhãn lành/ác của toàn ảnh cho từng khung.',
    'Ảnh JPG không có thang HU và pixel spacing: không quy đổi kích thước sang mm.',
]

def _largest(mask):
    labeled,n=ndimage.label(mask)
    if not n:
        return np.zeros_like(mask,dtype=bool)
    sizes=np.bincount(labeled.ravel())
    sizes[0]=0
    return labeled==int(sizes.argmax())

def estimate_lung_mask(gray):
    """Air-rich internal regions; this estimate is not a verified segmentation."""
    image=gray.astype(float)
    smooth=ndimage.gaussian_filter(image,1.)
    threshold=max(20.,.55*otsu_threshold(gray))
    body=smooth>threshold
    body=ndimage.binary_opening(body,iterations=2)
    body=ndimage.binary_fill_holes(_largest(body))
    if body.mean()<.1:
        return np.zeros_like(body)
    yy,xx=np.where(body)
    y0,y1=int(yy.min()),int(yy.max())
    x0,x1=int(xx.min()),int(xx.max())
    interior=ndimage.binary_erosion(body,iterations=2)
    air_threshold=float(np.clip(np.percentile(image[interior],40),45,125)) if interior.any() else 80.
    air=(smooth<air_threshold)&interior
    labels,n=ndimage.label(air)
    components=[]
    for idx in range(1,n+1):
        ys,xs=np.where(labels==idx)
        area=len(ys)
        if area<gray.size*.008 or area>gray.size*.4:
            continue
        cx,cy=float(xs.mean()),float(ys.mean())
        nx=(cx-x0)/max(x1-x0,1)
        ny=(cy-y0)/max(y1-y0,1)
        if not (.1<nx<.9 and .1<ny<.88):
            continue
        # Exclude long air gaps beneath the chest/scanner table.
        if (xs.max()-xs.min())>3.5*max(ys.max()-ys.min(),1):
            continue
        components.append((area,idx))
    lung=np.zeros_like(body)
    for _,idx in sorted(components,reverse=True)[:2]:
        piece=ndimage.binary_fill_holes(labels==idx)
        piece=ndimage.binary_closing(piece,iterations=2)
        lung|=piece
    lung=ndimage.binary_dilation(lung,iterations=2)&interior
    return lung

def _iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    bb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return intersection/max(aa+bb-intersection,1e-9)

def propose_candidates(path,max_candidates=6):
    if not 1<=max_candidates<=20:
        raise ValueError('max_candidates must be between 1 and 20')
    with Image.open(path) as source:
        source=ImageOps.exif_transpose(source).convert('L')
        width,height=source.size
        ratio=min(1.,512/max(width,height))
        work_size=(max(1,round(width*ratio)),max(1,round(height*ratio)))
        gray=np.asarray(source.resize(work_size,Image.Resampling.BILINEAR),dtype=np.uint8)
    result={'method':METHOD,'trained_detector':False,'validated':False,'bbox_format':'xyxy_pixels','image_width':width,'image_height':height,'candidates':[],'display_limit':max_candidates,'confirmed_nodule_count':None,'limitations':LIMITATIONS,'status':'no_candidates'}
    if min(gray.shape)<64 or np.ptp(gray)<8:
        result['status']='insufficient_image_information'
        return result
    mask=estimate_lung_mask(gray)
    result['estimated_lung_fraction']=float(mask.mean())
    if mask.mean()<.025:
        result['status']='unable_to_estimate_lung_region'
        return result
    image=gray.astype(float)/255.
    sigmas=[1.5,2.3,3.3,4.8,6.8,9.]
    response=np.stack([-sigma*sigma*ndimage.gaussian_laplace(image,sigma=sigma) for sigma in sigmas])
    threshold=max(.018,float(np.percentile(response[:,mask],98)))
    peaks=(response==ndimage.maximum_filter(response,size=(3,5,5),mode='nearest'))&(response>=threshold)&mask[None,:,:]
    locations=np.argwhere(peaks)
    if not len(locations):
        return result
    locations=sorted(locations,key=lambda pos:float(response[tuple(pos)]),reverse=True)[:150]
    distance=ndimage.distance_transform_edt(mask)
    H,W=gray.shape
    proposed=[]
    for scale,y,x in locations:
        sigma=sigmas[int(scale)]
        if distance[y,x]<max(2.,1.05*sigma):
            continue
        radius=max(3,int(math.ceil(math.sqrt(2)*sigma)))
        context=2*radius
        x0,x1=max(0,int(x)-context),min(W,int(x)+context+1)
        y0,y1=max(0,int(y)-context),min(H,int(y)+context+1)
        yy,xx=np.mgrid[y0:y1,x0:x1]
        rr=np.hypot(xx-x,yy-y)
        inner=(rr<=.7*radius)&mask[y0:y1,x0:x1]
        ring=(rr>=1.3*radius)&(rr<=1.9*radius)&mask[y0:y1,x0:x1]
        patch=image[y0:y1,x0:x1]
        if inner.sum()<4 or ring.sum()<8:
            continue
        contrast=float(patch[inner].mean()-np.median(patch[ring]))
        if contrast<.045:
            continue
        bright=(patch>np.median(patch[ring])+.45*contrast)&mask[y0:y1,x0:x1]
        lab,n=ndimage.label(bright)
        component_id=int(lab[int(y)-y0,int(x)-x0])
        if not component_id:
            continue
        ys,xs=np.where(lab==component_id)
        if len(ys)<4:
            continue
        bh=int(ys.max()-ys.min()+1)
        bw=int(xs.max()-xs.min()+1)
        if max(bh,bw)>3.4*radius or max(bh,bw)/max(min(bh,bw),1)>2.6:
            continue
        pad=max(2,round(radius*.4))
        bx0=max(0,int(xs.min())+x0-pad)
        by0=max(0,int(ys.min())+y0-pad)
        bx1=min(W,int(xs.max())+x0+pad+1)
        by1=min(H,int(ys.max())+y0+pad+1)
        bbox=[bx0*width/W,by0*height/H,bx1*width/W,by1*height/H]
        if any(_iou(bbox,b['bbox_xyxy'])>.15 for b in proposed):
            continue
        proposed.append({'id':len(proposed)+1,'bbox_xyxy':[round(float(v),2) for v in bbox],'label':'Vùng nghi ngờ','source':'image_processing_candidate','confirmed':False})
        if len(proposed)>=max_candidates:
            break
    result['candidates']=proposed
    result['status']='candidate_proposals' if proposed else 'no_candidates'
    return result
