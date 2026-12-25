import os,sys,struct,statistics as st,heapq
import numpy as np
P=os.environ.get('EXPERT_PROFILE','expert-profile-learned.bin')
raw=open(P,'rb').read(); n=10240
best=None
for off in range(0,min(len(raw),256),4):
    a=np.frombuffer(raw,dtype=np.uint32,count=min(2*n,(len(raw)-off)//4),offset=off)
    if len(a)>=2*n:
        l,e=a[0::2],a[1::2]
        if l.max()<40 and e.max()<256 and len(set(zip(l.tolist(),e.tolist())))==n: best=[(int(x),int(y)) for x,y in zip(l,e)];print('pairs u32 at',off);break
    if len(a)>=n and best is None and a[:n].max()<n and len(set(a[:n].tolist()))==n: best=[(int(x)//256,int(x)%256) for x in a[:n]];print('index u32 at',off);break
if best is None: 
    for off in range(0,64,2):
        a=np.frombuffer(raw,dtype=np.uint16,count=min(2*n,(len(raw)-off)//2),offset=off)
        if len(a)>=2*n and a[0::2].max()<40 and a[1::2].max()<256: best=[(int(x),int(y)) for x,y in zip(a[0::2],a[1::2])];print('pairs u16 at',off);break
if best is None: print('format?',len(raw)); sys.exit()
W=[];cur=None
for l in open('route.txt'):
    h,_,b=l.partition('|');p=h.split()
    if len(p)<4: continue
    L=int(p[0]);e=[tuple(map(int,x.split(':'))) for x in b.split()]
    if L==0: cur=[None]*40;W.append((int(p[1]),cur))
    if cur is not None: cur[L]=e
W=[w for w in W if all(x is not None for x in w[1])]
CAP=5252
def cost(m,r): # us of waiting for a layer with m missed experts, r rows
    cpu=35+22*m+9*r
    return max(0,cpu-170)
def report(name,mis,co,sw):
    print('%-46s miss %.2f%%  wait/window %4.0f us  swaps/window %.1f'%(name,100*mis[0]/mis[1],co/len(W),sw/len(W)))
# what the engine did
mi=tt=0;co=0
for T,w in W:
    for L in range(40):
        m=[x for x in w[L] if x[2]==0]; mi+=sum(x[1] for x in m);tt+=sum(x[1] for x in w[L]);co+=cost(len(m),sum(x[1] for x in m))
report('engine (recorded)',(mi,tt),co,0)
def run(name,every=2,decay=.92,maxs=192,gain=3.,cross=False,init=None,prior=0.,conv=0.):
    res=np.zeros((40,256),bool)
    for l,e in (init or best[:CAP]): res[l,e]=True
    use=np.zeros((40,256))
    if prior:
        for i,(l,e) in enumerate(best): use[l,e]=prior*(1-i/n)
    mi=tt=0;co=0;sw=0
    for i,(T,w) in enumerate(W):
        for L in range(40):
            m=r=0
            for e,c,_ in w[L]:
                tt+=c
                if not res[L,e]: m+=1;r+=c
            mi+=r; co+=cost(m,r)
            f=1+conv*(m) if conv else 1
            for e,c,_ in w[L]: use[L,e]+=c*f
        if maxs and (i+1)%every==0:
            k=0
            if cross:
                o=np.argwhere(~res); g=use[~res]; oi=np.argsort(-g)[:maxs]
                v=np.argwhere(res); u=use[res]; vi=np.argsort(u)[:maxs]
                for a,b in zip(oi,vi):
                    if g[a]<u[b]+gain: break
                    res[tuple(o[a])]=True;res[tuple(v[b])]=False;k+=1
            else:
                c=[]
                for L in range(40):
                    o=np.flatnonzero(~res[L]);v=np.flatnonzero(res[L])
                    o=o[np.argsort(-use[L,o])][:20];v=v[np.argsort(use[L,v])][:20]
                    for a,b in zip(o,v):
                        d=use[L,a]-use[L,b]
                        if d<gain: break
                        c.append((d,L,a,b))
                c.sort(reverse=True)
                for d,L,a,b in c[:maxs]: res[L,a]=True;res[L,b]=False;k+=1
            sw+=k; use*=decay
    report(name,(mi,tt),co,sw)
if __name__=='__main__':
    run('static learned',maxs=0)
    run('engine-like in layer d.92 g3')
    for d in (.95,.97,.98,.99): run('in layer d%.2f g3'%d,decay=d)
    for g in (1,2,5): run('in layer d.97 g%d'%g,decay=.97,gain=g)
    run('every window d.96 g3',every=1,decay=.96)
    for d in (.92,.97,.985): run('across layers d%.3f g3'%d,decay=d,cross=True)
    for pr in (3,10,30): run('in layer d.97 g3 prior %d (decays)'%pr,decay=.97,prior=pr)
    from collections import Counter
    C=Counter()
    for T,w in W:
        for L in range(40):
            for e,c,_ in w[L]: C[(L,e)]+=c
    run('oracle: best static for this exact text',maxs=0,init=[k for k,_ in C.most_common(CAP)])
