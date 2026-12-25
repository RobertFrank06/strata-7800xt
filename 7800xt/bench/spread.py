# spread.py FILE...: STRATA_FOLLOW_LOGPOS files of runs over the same forced text; how far they differ, and the odd token (2878, 318)
import sys,itertools,statistics as st,math,hashlib
def L(f):
    o={};s=0;prev=-1
    for l in open(f):
        a=l.split('\t'); p=int(a[0]); s+=p<prev-20; prev=p; o[(s,p)]=(int(a[1]),float(a[2]),int(a[3]))
    return o
R=[L(f) for f in sys.argv[1:]]
K=[k for k in R[0] if all(k in r and r[k][0]==R[0][k][0] for r in R)]
for f,r in zip(sys.argv[1:],R):
    odd=[round(math.exp(v[1]),5) for k,v in r.items() if k[1]==2878 and v[0]==318]
    print(f.split('/')[-1],len(r),'hash',hashlib.md5(str([r[k] for k in K]).encode()).hexdigest()[:8],'odd token',odd,'mean logp %.6f'%st.mean(r[k][1] for k in K))
P=[]
for a,b in itertools.combinations(R,2):
    d=sorted(abs(a[k][1]-b[k][1]) for k in K); P.append((st.mean(d),d[int(.99*len(d))],d[-1],sum(a[k][2]!=b[k][2] for k in K)))
if P: print('pairs',len(P),'tokens',len(K),'| mean diff %.5f'%st.mean(p[0] for p in P),'p99 %.4f'%st.mean(p[1] for p in P),'max %.3f'%max(p[2] for p in P),'best token differs %.1f'%st.mean(p[3] for p in P))
