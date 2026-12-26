# make_samples.py part.jsonl.zst out per_drawing [limit]: pieces of drawings, clean at four times the size without soft edges ("crisp"), and as a
# perfect picture ("soft") at the size of the input. Both go into one PNG-coded record file.
import sys,io,os,json,random,struct,hashlib,re,time,numpy as np,cv2,resvg_py,zstandard
from multiprocessing import Pool
N=112; K=4; H=N*K
cv2.setNumThreads(1)
def png(svg,w,h):
    a=cv2.imdecode(np.frombuffer(bytes(resvg_py.svg_to_bytes(svg_string=svg,width=w,height=h)),np.uint8),cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim!=3 or a.shape[2]!=4: raise ValueError('empty')
    return cv2.cvtColor(a,cv2.COLOR_BGRA2RGBA)
num=re.compile(r'[-+]?[\d.]+(?:e[-+]?\d+)?')
def box(svg):
    m=re.search(r'<svg\b[^>]*>',svg,re.S); t=m.group(0); v=re.search(r'viewBox\s*=\s*["\']([^"\']+)',t)
    if v: b=[float(x) for x in num.findall(v.group(1))][:4]
    else:
        g=lambda k: float(num.search(re.search(r'\b'+k+r'\s*=\s*["\']([^"\']+)',t).group(1)).group(0)); b=[0,0,g('width'),g('height')]
    if len(b)<4 or b[2]<=0 or b[3]<=0: raise ValueError('box')
    return m,t,b
def crop(svg,parts,b,crisp):
    m,t,_=parts
    for k in ('viewBox','width','height','preserveAspectRatio','shape-rendering'): t=re.sub(r'\s'+k+r'\s*=\s*("[^"]*"|\'[^\']*\')','',t)
    t=t[:4]+f' viewBox="{b[0]} {b[1]} {b[2]} {b[3]}" width="100" height="100" preserveAspectRatio="none"'+(' shape-rendering="crispEdges"' if crisp else '')+t[4:]
    return svg[:m.start()]+t+svg[m.end():]
def over(rgb,a,bot): return rgb*a+bot*(1-a)
def grow(alpha,r): # distance beyond the shape, in fine cells
    return cv2.distanceTransform((alpha<.5).astype(np.uint8),cv2.DIST_L2,5)<=r
def color(r,kind='any'):
    if kind=='paper': return np.array(r.choice([(255,)*3]*5+[(238,)*3]*3+[(247,)*3]*3+[(250,250,250),(225,230,240),(228,218,208),(250,214,120),(20,20,24),(60,90,160),(230,60,60)]),float)
    if kind=='dark': return np.array([r.randrange(0,50)]*3,float)+np.array([r.randrange(-8,25) for _ in range(3)]).clip(0)
    return np.array([r.randrange(256) for _ in range(3)],float)
def scene(svg,parts,r,thumb):
    m,t,b=parts; big=max(b[2],b[3]); S=float(np.exp(r.uniform(np.log(110),np.log(1300)))) # longest side in input pixels
    style=r.choices(['plain','sticker','outline'],[.55,.35,.10])[0]
    pad=r.randrange(4,18) if style!='plain' else 0; ink=r.uniform(.6,5) if style=='outline' or style=='sticker' and r.random()<.35 else 0; cut=r.uniform(.5,1.6) if style=='sticker' and r.random()<.3 else 0
    M=(int(pad+ink+cut)+14) if style!='plain' else 0
    u=big/S # user units per input pixel
    e=thumb['edges']; cy,cx=e[r.randrange(len(e))]; f=thumb['f']; x=b[0]+(cx+r.random())*f; y=b[1]+(cy+r.random())*f
    if style!='plain' and r.random()<.5: # towards the outside
        ang=r.uniform(0,6.283); x+=np.cos(ang)*u*r.uniform(0,N/2); y+=np.sin(ang)*u*r.uniform(0,N/2)
    x-=u*N*r.uniform(.25,.75); y-=u*N*r.uniform(.25,.75); q=(N+2*M)*u; o=[x-M*u,y-M*u,q,q]; W=(N+2*M)*K
    A=png(crop(svg,parts,o,True),W,W).astype(np.float32); B=png(crop(svg,parts,o,False),W,W).astype(np.float32)
    if r.random()<.35: k=r.choice([-1,0,1]); A=cv2.flip(A,k); B=cv2.flip(B,k)
    ac,bc=A[...,3:]/255,B[...,3:]/255; A,B=A[...,:3],B[...,:3]
    paper=color(r,'paper') if r.random()<.8 else color(r); P=np.broadcast_to(paper.astype(np.float32),A.shape).copy()
    if r.random()<.12:
        c2=color(r); g=np.linspace(0,1,W,dtype=np.float32)[None,:,None]; g=g if r.random()<.5 else g.transpose(1,0,2); P=P*(1-g)+c2.astype(np.float32)*g
    C,D=P.copy(),P.copy()
    if style!='plain':
        al=bc[...,0]; r1=ink*K; r2=(ink+pad)*K; r3=r2+cut*K; inner=al
        rim=np.array(r.choice([(255,)*3]*6+[(254,)*3,(245,)*3,(20,20,28)]),np.float32); outer=grow(al,r3 if style=='sticker' else r1)
        if r.random()<.7:
            s=r.uniform(1.5,8)*K; dx,dy=[int(r.uniform(-4,4)*K) for _ in 'xy']; sh=cv2.GaussianBlur(np.roll(outer.astype(np.float32),(dy,dx),(0,1)),(0,0),s)[...,None]*r.uniform(.08,.6); C*=1-sh; D*=1-sh
        def lay(mask,c):
            mm=mask[...,None].astype(np.float32); C[:]=over(c,mm,C); D[:]=over(c,mm,D)
        if style=='sticker':
            if cut: lay(grow(al,r3),np.array([r.randrange(170,235)]*3,np.float32) if r.random()<.8 else color(r).astype(np.float32))
            lay(grow(al,r2),rim)
        if ink: lay(grow(al,r1),(color(r,'dark') if r.random()<.8 else color(r)).astype(np.float32))
    C=over(A,ac,C); D=over(B,bc,D)
    if M: C=C[M*K:-M*K,M*K:-M*K]; D=D[M*K:-M*K,M*K:-M*K]
    if r.random()<.45: # a linear change of colours keeps mixtures mixtures
        k=r.random()
        if k<.4: p=r.sample(range(3),3); C,D=C[...,p],D[...,p]
        elif k<.6: C,D=255-C,255-D
        elif k<.75:
            w=np.array([.299,.587,.114],np.float32); C=np.repeat((C@w)[...,None],3,2); D=np.repeat((D@w)[...,None],3,2)
        else: lo=r.uniform(0,70); hi=r.uniform(150,255); C=lo+C*(hi-lo)/255; D=lo+D*(hi-lo)/255
    D=D.reshape(N,K,N,K,3).mean((1,3))
    return C.round().clip(0,255).astype(np.uint8),D.round().clip(0,255).astype(np.uint8)
def work(a):
    svg,seed,per=a; out=[]; r=random.Random(seed)
    try:
        if 'data:image' in svg or '<image' in svg or '<foreignObject' in svg: return out
        parts=box(svg); b=parts[2]; big=max(b[2],b[3]); f=big/160
        th=png(crop(svg,parts,[b[0],b[1],big,big],False),160,160).astype(int); v=th[...,:3]*(th[...,3:]/255)+128*(1-th[...,3:]/255)
        g=np.zeros((160,160)); g[:,1:]=np.abs(np.diff(v,axis=1)).max(2); g[1:]=np.maximum(g[1:],np.abs(np.diff(v,axis=0)).max(2)); e=np.argwhere(g>18)
        if len(e)<150 or (th[...,3]>20).mean()<.04: return out
        th=dict(edges=e,f=f)
        for _ in range(per if len(e)>900 else max(1,per//2)):
            C,D=scene(svg,parts,r,th)
            if (np.abs(C.astype(int)-C[0,0]).max(2)>12).mean()<.02: continue
            ok1,c=cv2.imencode('.png',C[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,4]); ok2,d=cv2.imencode('.png',D[...,::-1]); out.append((c.tobytes(),d.tobytes()))
    except BaseException as ex:
        if isinstance(ex,KeyboardInterrupt): raise
    return out
def drawings(path,limit):
    n=0
    with open(path,'rb') as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh),encoding='utf8'):
            j=json.loads(line); s=j.get('svg_content') or ''
            if not 1500<len(s)<140000: continue
            yield s,int(hashlib.md5(s.encode()).hexdigest()[:12],16); n+=1
            if limit and n>=limit: return
if __name__=='__main__':
    src,out,per=sys.argv[1],sys.argv[2],int(sys.argv[3]); limit=int(sys.argv[4]) if len(sys.argv)>4 else 0; os.makedirs(os.path.dirname(out) or '.',exist_ok=True); t=time.time(); n=k=0
    F={s:(open(f'{out}.{s}.bin','wb'),open(f'{out}.{s}.idx','wb')) for s in('train','test')}; at={s:0 for s in F}
    with Pool(int(os.environ.get('WORKERS','20')),maxtasksperchild=400) as p:
        for recs in p.imap_unordered(work,((s,h,per) for s,h in drawings(src,limit)),chunksize=4):
            k+=1; 
            # a drawing is wholly in one part
            s='test' if recs and int(hashlib.md5(recs[0][1]).hexdigest()[:4],16)%40==0 else 'train'
            for c,d in recs:
                F[s][0].write(c+d); F[s][1].write(struct.pack('<QII',at[s],len(c),len(d))); at[s]+=len(c)+len(d); n+=1
            if k%2000==0: print(k,n,round(time.time()-t),flush=True)
    print('done',k,n,at,round(time.time()-t))
