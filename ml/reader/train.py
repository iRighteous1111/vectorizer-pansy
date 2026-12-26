# train.py name minutes batch [resume.pt] : trains, keeps a running mean of the weights
import sys,time,math,os,copy,torch,torch.nn.functional as F
from network import Reader; from samples import Samples
def parts(C): # where neighbours differ; -1: too slight to say
    def one(d): d=d.abs().amax(1); return torch.where(d>4.5,1.,torch.where(d>2.2,-1.,0.))
    x=F.pad(one(C[...,1:]-C[...,:-1]),(0,1),value=-1.); y=F.pad(one(C[...,1:,:]-C[...,:-1,:]),(0,0,0,1),value=-1.); return torch.stack([x,y],1)
def loss(net,X,C,m=8):
    X=X.float()/255; Cf=C.float(); T=parts(Cf); q=m*4
    with torch.autocast('cuda',torch.float16): c,b=net(X)
    c,b=c.float()[...,q:-q,q:-q],b.float()[...,q:-q,q:-q]; Cf=Cf[...,q:-q,q:-q]/255; T=T[...,q:-q,q:-q]
    near=F.max_pool2d((T>0).float().amax(1,True),9,1,4); w=.25+near*1.75
    lc=((c-Cf).abs().mean(1,True)*w).mean()
    k=(T>=0).float(); lb=(F.binary_cross_entropy_with_logits(b,T.clamp(min=0),reduction='none',pos_weight=torch.tensor(3.,device=b.device))*k*w.expand_as(k)).sum()/k.sum()
    return lc,lb,c,b,Cf,T
@torch.no_grad()
def score(net,dl):
    net.eval(); a=torch.zeros(6,device='cuda')
    for X,C in dl:
        lc,lb,c,b,Cf,T=loss(net,X.cuda(),C.cuda()); p=b>0; t=T>0; ok=T>=0
        grow=lambda v:F.max_pool2d(v.float().amax(1,True),3,1,1)>0
        P,Q=(p&ok).any(1,True),t.any(1,True); a+=torch.stack([lc*0+(c.clamp(0,1)-Cf).abs().mean()*255,lb,(P&grow(t)).sum().float(),P.sum().float(),(Q&grow(p)).sum().float(),Q.sum().float()])
    n=max(1,len(dl)); pr,re=(a[2]/a[3]).item(),(a[4]/a[5]).item(); net.train(); return dict(colour=a[0].item()/n,border=a[1].item()/n,precision=pr,recall=re,F=2*pr*re/(pr+re+1e-9))
if __name__=='__main__':
    name,mins,bs=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); torch.backends.cudnn.benchmark=True
    kw=eval(os.environ.get('NET','{}')); net=Reader(**kw).cuda().to(memory_format=torch.channels_last); print('param',sum(p.numel() for p in net.parameters())/1e6)
    ema=copy.deepcopy(net); lr=float(os.environ.get('LR','6e-4')); opt=torch.optim.AdamW(net.parameters(),lr,betas=(.9,.98),weight_decay=1e-3); sc=torch.amp.GradScaler('cuda'); it=0
    if len(sys.argv)>4: s=torch.load(sys.argv[4]); net.load_state_dict(s['net']); ema.load_state_dict(s['ema']); 
    V=os.environ.get('SAMPLES','samples'); dv=torch.utils.data.DataLoader(Samples(V+'/p_*.test.bin',seed=7,limit=1500),64,num_workers=2,persistent_workers=True)
    def load(): # new files are picked up at every round
        tr=Samples(V+'/p_*.train.bin'); print('samples',len(tr),flush=True); assert len(tr)>=bs,'fewer samples than one batch'; return torch.utils.data.DataLoader(tr,bs,shuffle=True,num_workers=12,pin_memory=True,drop_last=True,prefetch_factor=4)
    t0=time.time(); last=t0; A=[0,0]; k=0; end=False
    while not end:
        for X,C in load():
            f=(time.time()-t0)/(mins*60)
            if f>=1: end=True; break
            for g in opt.param_groups: g['lr']=lr*min(1,(it+1)/500)*(.5+.5*math.cos(math.pi*f))+1e-6
            X=X.cuda(non_blocking=True); C=C.cuda(non_blocking=True); lc,lb,*_=loss(net,X,C); opt.zero_grad(set_to_none=True); sc.scale(8*lc+lb).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); sc.step(opt); sc.update(); it+=1
            d=min(.9995,(it+1)/(it+20))
            with torch.no_grad(): torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-d)
            A[0]+=lc.detach(); A[1]+=lb.detach(); k+=1
            if it%1000==0:
                print(it,round(time.time()-t0),'s colour %.4f border %.4f'%(A[0]/k,A[1]/k),flush=True); A=[0,0]; k=0
            if time.time()-last>600: last=time.time(); print('   ',{a:round(b,4) for a,b in score(ema,dv).items()},flush=True); torch.save(dict(net=net.state_dict(),ema=ema.state_dict(),kw=kw),f'{name}.pt')
    torch.save(dict(net=net.state_dict(),ema=ema.state_dict(),kw=kw),f'{name}.pt'); print('done',it,{a:round(b,4) for a,b in score(ema,dv).items()})
