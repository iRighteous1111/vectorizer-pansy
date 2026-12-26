import cv2,numpy as np
cv2.setNumThreads(1)
DN=[cv2.INTER_AREA,cv2.INTER_AREA,cv2.INTER_CUBIC,cv2.INTER_LINEAR,cv2.INTER_LANCZOS4]; UP=[cv2.INTER_CUBIC,cv2.INTER_LINEAR,cv2.INTER_LANCZOS4]
def squeeze(x,r):
    y0,x0=r.integers(0,16,2); h,w=x.shape[:2]; p=cv2.copyMakeBorder(x,int(y0),16-int(y0),int(x0),16-int(x0),cv2.BORDER_REFLECT_101)
    k=r.random(); q=int(r.triangular(25,82,98))
    if k<.68:
        a=[cv2.IMWRITE_JPEG_QUALITY,q]
        if r.random()<.25: a+=[cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
        e=cv2.imencode('.jpg',p[...,::-1],a)[1]
    else: e=cv2.imencode('.webp',p[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,q])[1]
    return cv2.imdecode(e,cv2.IMREAD_COLOR)[...,::-1][y0:y0+h,x0:x0+w]
def spoil(x,r):
    """x: uint8 picture, r: numpy Generator"""
    if r.random()<.12: return x.copy()
    h,w=x.shape[:2]; f=x.astype(np.float32); u8=lambda v:np.ascontiguousarray(v.round().clip(0,255).astype(np.uint8))
    def small(f,lo,hi):
        k=float(np.exp(r.uniform(np.log(lo),np.log(hi)))); a,b=max(8,round(w/k)),max(8,round(h/k)); g=cv2.resize(f,(a,b),interpolation=int(r.choice(DN)))
        if r.random()<.4: g=squeeze(u8(g),r).astype(np.float32)
        return cv2.resize(g,(w,h),interpolation=int(r.choice(UP)))
    if r.random()<.5: f=small(f,1.1,3.0)
    if r.random()<.3: f=cv2.GaussianBlur(f,(0,0),float(r.uniform(.3,1.1)))
    if r.random()<.2: f=f+float(r.uniform(.3,1.5))*(f-cv2.GaussianBlur(f,(0,0),float(r.uniform(.6,1.6))))
    if r.random()<.15:
        s=float(r.uniform(1,8)); n=r.normal(0,s,(h,w,1 if r.random()<.5 else 3)).astype(np.float32); f=f+(cv2.GaussianBlur(n,(0,0),.7).reshape(n.shape) if r.random()<.3 else n)
    f=u8(f)
    if r.random()<.88:
        f=squeeze(f,r)
        if r.random()<.35:
            if r.random()<.3: f=u8(small(f.astype(np.float32),1.02,1.5))
            f=squeeze(np.ascontiguousarray(f),r)
    return np.ascontiguousarray(f)
