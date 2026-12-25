import sys,re,statistics as st
from collections import defaultdict
W=[]
for f in sys.argv[1:]:
    for l in open(f,errors='ignore'):
        m=re.search(r'stall (\d+) (\d+) (\d+) \| (.*)',l)
        if m: W.append((int(m[1]),int(m[2]),int(m[3]),[tuple(map(float,x.split(':'))) for x in m[4].split() if re.match(r'-?\d+:-?\d+$',x)]))
print('windows',len(W)); 
T=max(set(w[0] for w in W),key=[w[0] for w in W].count); X=[w for w in W if w[0]==T and len(w[3])==39]
print('T',T,'n',len(X),'first ring',st.median(w[1] for w in X),'ngram read median %.0f p90 %.0f'%(st.median(w[2] for w in X),sorted(w[2] for w in X)[int(.9*len(X))]))
base=[sorted(w[3][k][1] for w in X)[len(X)//10] for k in range(39)]
tot=[sum(w[3][k][1]-base[k] for k in range(39)) for w in X]
print('sum of base %.0f, mean excess %.0f us per window'%(sum(base),st.mean(tot)))
B=defaultdict(list)
for w in X:
    for k in range(1,39): B[min(int(w[3][k][0]//40)*40,400)].append(w[3][k][1]-base[k])
for b in sorted(B): print('cpu %3d+ us: layers per window %.1f, extra time %.0f us, per window %.0f'%(b,len(B[b])/len(X),st.mean(B[b]),sum(B[b])/len(X)))
print('layer0: cpu %.0f next %.0f base %.0f'%(st.median(w[3][0][0] for w in X),st.median(w[3][0][1] for w in X),base[0]), 'base others',[round(x) for x in base[1:12]])
