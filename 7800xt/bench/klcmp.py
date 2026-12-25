# klcmp.py ref other...: KL(ref || other) over the ref's 20 most likely next tokens plus the rest as one bin, and how often the best token agrees
import json,sys,math
L=lambda n: json.load(open(f'out/{n}.kl.json'))
a=L(sys.argv[1])
for n in sys.argv[2:]:
    b=L(n); K=[];same=0;conf=0;cs=0
    for x,y in zip(a,b):
        if not x or not y: continue
        fl=min(y.values()); p=[math.exp(v) for v in x.values()]; q=[math.exp(y.get(k,fl)) for k in x]
        rp=max(1e-9,1-sum(p)); rq=max(1e-9,1-sum(q)); K.append(sum(u*math.log(u/w) for u,w in zip(p,q) if u>0)+rp*math.log(rp/rq))
        t=max(x,key=x.get)==max(y,key=y.get); same+=t
        if max(x.values())>math.log(.5): conf+=1; cs+=t
    K.sort(); N=len(K); print(f'{sys.argv[1]} against {n}: positions {N}, KL mean {sum(K)/N:.5f} median {K[N//2]:.5f} p95 {K[int(.95*N)]:.4f} max {K[-1]:.3f}; best token same {100*same/N:.1f}%, where the reference was over 50% sure {100*cs/max(1,conf):.1f}% of {conf}')
