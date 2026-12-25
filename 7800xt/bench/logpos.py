# logpos.py DIR: compares STRATA_FOLLOW_LOGPOS files n1..n3 (short windows) and w1..w3 (long windows) token by token
import sys,itertools,statistics as st
D=sys.argv[1]
def L(f):
    o={};s=0;prev=-1
    for l in open(f'{D}/{f}.txt'):
        a=l.split('\t'); p=int(a[0]); s+=p<prev-20; prev=p; o[(s,p)]=(int(a[1]),float(a[2]),int(a[3]),float(a[4]))
    return o
R={k:L(k) for k in('n1','n2','n3','w1','w2','w3')}
def cmp(a,b):
    A,B=R[a],R[b]; K=[k for k in A if k in B and A[k][0]==B[k][0]]; d=sorted(abs(A[k][1]-B[k][1]) for k in K); N=len(d)
    return f'{a} {b}: tokens {N}, mean diff {st.mean(d):.5f}, p99 {d[int(.99*N)]:.4f}, max {d[-1]:.3f}, best token differs {sum(A[k][2]!=B[k][2] for k in K)}'
for a,b in itertools.combinations(R,2): print(cmp(a,b))
for g in 'nw': print(g,'mean logp of the text',[round(st.mean(v[1] for v in R[g+str(i)].values()),6) for i in(1,2,3)])
K=[k for k in R['n1'] if all(k in r and r[k][0]==R['n1'][k][0] for r in R.values())]
m=lambda g,k:st.mean(R[g+str(i)][k][1] for i in(1,2,3))
print('largest shifts, segment/position: logp short x3 | long x3')
for k in sorted(K,key=lambda k:-abs(m('n',k)-m('w',k)))[:12]: print(k,R['n1'][k][0],[round(R['n'+str(i)][k][1],3) for i in(1,2,3)],[round(R['w'+str(i)][k][1],3) for i in(1,2,3)])
print('least certain tokens in short windows'); 
for k in sorted(K,key=lambda k:m('n',k))[:6]: print(k,R['n1'][k][0],[round(R['n'+str(i)][k][1],3) for i in(1,2,3)],[round(R['w'+str(i)][k][1],3) for i in(1,2,3)])
