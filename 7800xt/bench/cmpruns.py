"""Difference in round time between two groups of saved speed runs, at equal window length, with a 95 % range.

    python3 cmpruns.py A1,A2,A3 B1,B2,B3 [--dir OUT_DIR] [--refit]      names or globs ('ad.*'), quoted; same test on both sides

verify = checking pass; round = verify + drafting + commit; "same CPU work" also evens out the number of expert uses on the CPU
(it hides gains that come from fewer CPU experts, e.g. more slots). Negative = B is faster.
First range: usual scatter of 143 saved agent runs. Second: only the scatter of the runs given (wide with few runs).
"""
import sys,re,glob,os,argparse
import numpy as np
from scipy.stats import t as tdist
p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('a');p.add_argument('b');p.add_argument('--dir',default=os.path.join(os.path.dirname(os.path.abspath(__file__)),'out'))
p.add_argument('--refit',action='store_true',help='fit the slopes on the given runs (other tests than speed_agent.py; wants 4+ a side)')
R=re.compile(r'timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window.*?verify ([\d.]+).*?CPU ([\d.]+)\].*?draft ([\d.]+).*?\(([\d.]+) entries\)')
# slopes per request: T, T*T, CPU entries per layer; usual scatter of one run (ms), 106 degrees of freedom
SLOPE={'verify':((1.013,.023,0),.057),'round':(None,None),'verify, same CPU work':((.700,.028,.405),.048)}
SLOPE['round']=SLOPE['verify']
def names(s,d):
    o=[]
    for x in s.split(','): o+=sorted(os.path.basename(f)[:-11] for f in glob.glob(os.path.join(d,x+'.engine.log')))
    return list(dict.fromkeys(o))
def load(n,d):
    m=[R.search(l) for l in open(os.path.join(d,n+'.engine.log'),errors='ignore') if 'decode timing:' in l]
    return np.array([[float(x) for x in g.groups()] for g in m if g])[1:]   # the first request is the warm-up
def compare(A,B,refit=False):
    X=np.stack(A+B); na,nb=len(A),len(B); side=np.r_[np.zeros(na),np.ones(nb)]; w=X[:,:,0]; fw=w.mean(0)/w.mean(0).sum(); out={}
    T=X[:,:,1]; f=np.stack([T,T*T,X[:,:,7]],-1)
    for k,(b,s0) in SLOPE.items():
        y=X[:,:,3 if k=='round' else 4]; use=[0,1,2] if 'CPU' in k else [0,1]
        if refit:   # weighted least squares inside each side and request
            P=[];Q=[]
            for s in (0,1):
                i=side==s
                for q in range(X.shape[1]):
                    ww=w[i,q]; r=np.sqrt(ww)
                    P.append((f[i,q][:,use]-np.average(f[i,q][:,use],axis=0,weights=ww))*r[:,None]); Q.append((y[i,q]-np.average(y[i,q],weights=ww))*r)
            c=np.linalg.lstsq(np.concatenate(P),np.concatenate(Q),rcond=None)[0]; b=np.zeros(3); b[use]=c
        e=((y-f@np.array(b))*fw).sum(1); a_,b_=e[side==0],e[side==1]; dof=na+nb-2; h=np.sqrt(1/na+1/nb)
        own=np.sqrt((((a_-a_.mean())**2).sum()+((b_-b_.mean())**2).sum())/dof) if dof>0 else float('nan')
        out[k]=(b_.mean()-a_.mean(), 1.983*s0*h, tdist.ppf(.975,dof)*own*h if dof>0 else float('nan'), own, s0)
    return out
def main():
    o=p.parse_args(); na,nb=names(o.a,o.dir),names(o.b,o.dir)
    if not na or not nb: sys.exit('no runs found for one side')
    if set(na)&set(nb): sys.exit('same run on both sides: '+' '.join(set(na)&set(nb)))
    A=[load(n,o.dir) for n in na]; B=[load(n,o.dir) for n in nb]
    if len({x.shape for x in A+B})!=1 or not A[0].size: sys.exit('runs have different numbers of requests: '+' '.join(f'{n}:{len(x)}' for n,x in zip(na+nb,A+B)))
    print('A:',*na,'\nB:',*nb); m=lambda Z,c:np.mean([(x[:,0]*x[:,c]).sum()/x[:,0].sum() for x in Z])
    for t,c in (('window length',1),('tokens kept',2),('CPU entries',7),('drafting ms',6),('round ms',3)): print(f'{t:14s} A {m(A,c):6.2f}  B {m(B,c):6.2f}')
    for k,(d,r0,r1,own,s0) in compare(A,B,o.refit).items():
        print(f'{k:22s} B-A {d:+.3f} ms  usual scatter {d-r0:+.3f}..{d+r0:+.3f}  own scatter {d-r1:+.3f}..{d+r1:+.3f}'+('  own scatter is far above usual: trust only the second range' if own>2*s0 else ''))
if __name__=='__main__': main()
