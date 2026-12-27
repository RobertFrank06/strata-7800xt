"""Speed as a chat grows: the tasks of speed_agent.py at several chat sizes on one engine, with the parts of a round.

    python3 speed_long.py KB,KB,... NAME[:ENV=V,--flag=V] ...      KB of code already in the chat (about 3.3 KB per 1,000 tokens); KINDS=edit,write picks tasks
"""
import sys,os,re,time,json
args=sys.argv[1:]; sys.argv=sys.argv[:1]
import speed_agent as A, restart_wait_lib as R
KINDS=os.environ.get('KINDS','edit,write,debug,summary').split(',')
FILES=[f for d in ('terminal/serve','7800xt/bench','terminal/tools') for f in sorted((R.ENGINE/d).rglob('*.py')) if '.venv' not in str(f)]
def history(kb):
    m=[]; left=kb*1000; i=100
    for f in FILES:
        if left<=0: break
        t=f.read_text(errors='ignore').replace('<|','< ')[:min(left,24000)]; left-=len(t); i+=1; n=str(f.relative_to(R.ENGINE))
        m+=[A.U(f'Read {n}.'),A.call(i,'read',{'path':n}),A.res(i,t),{'role':'assistant','content':f'I have read {n}.'}]
    return m
PAT=re.compile(r'timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens.*verify ([\d.]+) \(GPU-reach wait ([\d.]+).*CPU ([\d.]+)\].*draft ([\d.]+)')
for arm in args[1:] if __name__=='__main__' else []:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); A.TEMP=float(e.pop('TEMP','0')); A.LEN=int(e.pop('LEN','400'))
    c=R.config({**e,'STRATA_DECODE_TIMING':'1'}); S=R.D/f'{name}.spill'; c['args']+=['--conversation-spill-dir',str(S)]
    p,t=R.start(c,name,1); log=c['log']; print(name,flush=True); out={}
    try:
        A.HIST=[]; A.ask(A.S['write'][0][0],0,1,200)
        for kb in map(int,args[0].split(',')):
            A.HIST=history(kb); t=time.time(); A.ask([A.U('Say ok.')],0,1,4); rd=time.time()-t; pos=os.path.getsize(log); N=M=0; o=''; P=0; out[kb]={}
            for k in KINDS:
                rs=[A.ask(q,th,7+i) for i,(q,th) in enumerate(A.S[k])]; ts=[r['timings'] for r in rs]; n=sum(x['predicted_n'] for x in ts); ms=sum(x['predicted_ms'] for x in ts); N+=n; M+=ms; o+=f' {k} {1000*n/ms:4.0f}'
                P=max(P,max(x.get('prompt_n',0)+x.get('cache_n',0) for x in ts)); out[kb][k]=[r['choices'][0]['message'] for r in rs]
            w=[0]*7
            for l in open(log,errors='ignore').read()[pos:].splitlines():
                m=PAT.search(l)
                if m: n=int(m[1]); w=[w[0]+n]+[a+n*float(b) for a,b in zip(w[1:],m.groups()[1:])]
            T,K,V,G,C,D=[x/max(w[0],1) for x in w[1:]]
            print(f'  {P:6d} tokens  read {rd:5.1f} s |{o} | all {1000*N/M:5.1f} tok/s | asked {T:.2f} kept {K:.2f} | verify {V:.2f} ms (cpu {C:.2f}, wait {G:.2f}) draft {D:.2f}',flush=True)
        (R.D/f'{name}.long.json').write_text(json.dumps(out))
    finally:
        R.stop(p); __import__('shutil').rmtree(S,ignore_errors=True)
