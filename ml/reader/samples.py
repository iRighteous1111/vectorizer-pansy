import glob,os,numpy as np,cv2,torch,spoil
T=np.dtype([('at','<u8'),('c','<u4'),('d','<u4')])
class Samples(torch.utils.data.Dataset):
    def __init__(s,pat,seed=None,limit=None):
        s.f=sorted(glob.glob(pat)); s.ix=[np.fromfile(f[:-4]+".idx",T) for f in s.f]; s.ix=[x[x['at']+x['c']+x['d']<=os.path.getsize(f)] for f,x in zip(s.f,s.ix)]; s.n=np.cumsum([0]+[len(i) for i in s.ix]); s.seed=seed; s.mm=None; s.limit=limit
    def __len__(s): return min(s.limit or 10**12,int(s.n[-1]))
    def __getitem__(s,i):
        if s.mm is None: s.mm=[np.memmap(f,np.uint8,'r') for f in s.f]
        k=int(np.searchsorted(s.n,i,'right'))-1; e=s.ix[k][i-s.n[k]]; a=int(e['at']); c=s.mm[k][a:a+int(e['c'])]; d=s.mm[k][a+int(e['c']):a+int(e['c'])+int(e['d'])]
        C=cv2.imdecode(np.asarray(c),1)[...,::-1]; D=cv2.imdecode(np.asarray(d),1)[...,::-1]; r=np.random.default_rng(None if s.seed is None else s.seed+i)
        if s.seed is None:
            k=int(r.integers(4)); C,D=np.rot90(C,k),np.rot90(D,k)
            if r.random()<.5: C,D=C[:,::-1],D[:,::-1]
        if r.random()<.04: D=C[2::4,2::4] # drawn without soft edges
        X=spoil.spoil(np.ascontiguousarray(D),r)
        return torch.from_numpy(X.transpose(2,0,1).copy()),torch.from_numpy(np.ascontiguousarray(C).transpose(2,0,1).copy())
