# export.py model.pt reader_v1.bin : weights for the program, half precision
import sys,torch,numpy as np; from network import Reader
s=torch.load(sys.argv[1],map_location='cpu'); n=Reader(**s.get('kw',{})); n.load_state_dict(s['ema']); b=b'OKU1'+bytes([len(n.w)])+bytes(w//8 for w in n.w)+bytes(n.n)+bytes(n.m)
C=[n.stem]+[c for e in n.enc for r in e for c in(r.a,r.b)]+[c for e in n.dec for r in e for c in(r.a,r.b)]+[n.mid.a,n.mid.b]+list(n.down)+list(n.up)+[n.wide,n.out]
for c in C: b+=c.weight.detach().numpy().astype('<f2').tobytes()+c.bias.detach().numpy().astype('<f2').tobytes()
open(sys.argv[2],'wb').write(b); print(len(b)/1e6,'MB')
