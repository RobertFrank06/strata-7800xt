"""GPU time of a writing step, job by job, for each number of words checked at once, from a rocprofv3 kernel trace.

    python3 trace_steps.py k_kernel_trace.csv [WIDTH ...]        record it with EXE=<wrapper: rocprofv3 --kernel-trace -f csv ... -- strata "$@"> and any test here
A step runs from one two-stage output head of the model to the next (needs STRATA_HEAD_SCREEN=1); the drafter's own head has 7 rows.
"""
import csv,sys,re,collections,statistics as st
R=sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Kernel_Name']) for r in csv.DictReader(open(sys.argv[1])))
def short(n):
    n=re.sub(r'^void ','',n); n=n.replace('strata::kernels::','').replace('(anonymous namespace)::',''); d=0; o=''
    for ch in n:
        if ch=='(' and d==0: break
        d+=(ch=='<')-(ch=='>'); o+=ch
    return o
R=[(a,b,short(n)) for a,b,n in R]; heads=[(i,int(m[1])) for i,(a,b,n) in enumerate(R) if (m:=re.match(r'rvhead::score_kernel<(\d+)>',n))]
steps=collections.defaultdict(list)
for (i,t0),(j,t1) in zip(heads,heads[1:]):
    pass
main=[(i,t) for k,(i,t) in enumerate(heads) if not (t==7 and k and k+1<len(heads) and heads[k-1][1]!=7)]
for (i,_),(j,t) in zip(main,main[1:]):
    x=R[i+1:j+1]
    if x and x[-1][1]-x[0][0]<60e6 and not any('Prefill' in n or 'prefill' in n for _,_,n in x): steps[t].append(x)
print('steps by width:',{t:len(v) for t,v in sorted(steps.items())})
for t in map(int,sys.argv[2:]) if len(sys.argv)>2 else sorted(steps):
    v=steps[t]; tot=collections.Counter(); cnt=collections.Counter(); wall=[]; busy=[]
    for x in v:
        e=x[0][0]; b=0
        for a,z,n in x:
            tot[n]+=z-a; cnt[n]+=1; b+=max(0,z-max(a,e)); e=max(e,z)
        wall.append(e-x[0][0]); busy.append(b)
    n=len(v); print(f'\nwidth {t}: {n} steps, wall {st.median(wall)/1e6:.2f} ms, some job running {st.median(busy)/1e6:.2f} ms, {sum(cnt.values())/n:.0f} jobs')
    for k,q in tot.most_common(34): print(f'  {q/n/1e3:7.0f} us  {cnt[k]/n:6.1f} x {q/cnt[k]/1e3:6.1f}  {k[:120]}')
