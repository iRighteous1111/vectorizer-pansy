import torch,torch.nn as nn,torch.nn.functional as F
class RB(nn.Module):
    def __init__(s,c):
        super().__init__(); s.a=nn.Conv2d(c,c,3,padding=1); s.b=nn.Conv2d(c,c,3,padding=1); nn.init.zeros_(s.b.weight); nn.init.zeros_(s.b.bias)
    def forward(s,x): return x+s.b(F.relu(s.a(x)))
class Reader(nn.Module):
    """Reads a small, soft, compressed picture: colours without soft edges at four times the size, and where colours part."""
    def __init__(s,w=(48,80,128,192),n=(2,3,4,4),m=(2,2,2)):
        super().__init__(); s.w,s.n,s.m=w,n,m; L=len(w)
        s.stem=nn.Conv2d(3,w[0],3,padding=1)
        s.enc=nn.ModuleList(nn.Sequential(*[RB(w[i]) for _ in range(n[i])]) for i in range(L))
        s.down=nn.ModuleList(nn.Conv2d(w[i],w[i+1],2,stride=2) for i in range(L-1))
        s.up=nn.ModuleList(nn.Conv2d(w[i+1],w[i],1) for i in range(L-1))
        s.dec=nn.ModuleList(nn.Sequential(*[RB(w[i]) for _ in range(m[i])]) for i in range(L-1))
        s.wide=nn.Conv2d(w[0],96,3,padding=1); s.mid=RB(24); s.out=nn.Conv2d(24,20,3,padding=1)
    def forward(s,x):
        h=s.stem(x-.5); K=[]
        for i,e in enumerate(s.enc):
            h=e(h)
            if i<len(s.down): K.append(h); h=s.down[i](F.relu(h))
        for i in reversed(range(len(s.up))): h=s.dec[i](K[i]+F.interpolate(s.up[i](h),scale_factor=2,mode='nearest'))
        h=F.pixel_shuffle(s.wide(F.relu(h)),2); h=s.mid(h); y=F.pixel_shuffle(s.out(F.relu(h)),2)
        return F.interpolate(x,scale_factor=4,mode='nearest')+y[:,:3],y[:,3:]
