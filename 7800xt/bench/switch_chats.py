"""Two long chats in turn on one engine: how long parking one and bringing back the other takes, and whether the first-token scores stay the same.

    python3 switch_chats.py NAME[:ENV=V,...] NAME2:...      KB=N,N sizes of the two chats (280,200); ROUNDS=N switches back and forth (4)
Scores are compared with the first arm (KL); set STRATA_PREFILL_CPU_SHARE=0 in every arm for repeatable ones.
"""
import sys,os,re,time,shutil,statistics as st,numpy as np
args=sys.argv[1:]; sys.argv=sys.argv[:1]
import speed_agent as A, speed_long as L, restart_wait_lib as R
KB=[int(x) for x in os.environ.get('KB','280,200').split(',')]; N=int(os.environ.get('ROUNDS','4')); base=None
for arm in args:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); A.TEMP=0.0; A.HIST=[]
    for f in R.D.glob(f'{name}.logits.*'): f.unlink()
    e['STRATA_DUMP_FIRST_LOGITS']=str(R.D/f'{name}.logits'); c=R.config(e); S=R.D/f'{name}.spill'; c['args']+=['--conversation-spill-dir',str(S)]; p,_=R.start(c,name,1); W=[]
    try:
        C=[[A.U(f'Chat {i}.')]+L.history(k) for i,k in enumerate(KB)]
        for r in range(N+1):
            for i,m in enumerate(C):
                m+=[A.U(f'Round {r}: name one function from above. One line.')]; a=time.time(); A.ask(m,0,7,20); W.append(time.time()-a) if r else None
                m+=[{"role":"assistant","content":f"Function number {r}."}]
    finally: R.stop(p); shutil.rmtree(S,ignore_errors=True)
    T=(R.D/f'{name}.1.engine.log').read_text(errors='ignore'); g=lambda q:[(int(a),float(b)) for a,b in re.findall(q,T)]
    print(name,f'answer {st.median(W):.3f} s |','parked',' '.join(f'{a//1000}K {b:.0f}' for a,b in g(r'parked (\d+) tokens in ([\d.]+) ms')[-4:]),'ms | back',' '.join(f'{a//1000}K {b:.0f}' for a,b in g(r'(?:borrowed|restored|resumed) (\d+) tokens.*? in ([\d.]+) ms')[-4:]),'ms',flush=True)
    fs=sorted(R.D.glob(f'{name}.logits.*'),key=lambda f:int(f.suffix[1:]))[-2*N:]; X=[np.fromfile(f,np.float32).astype(np.float64) for f in fs]
    P=[x-x.max()-np.log(np.exp(x-x.max()).sum()) for x in X]; base=base or P; print('   KL',' '.join(f'{float((np.exp(b)*(b-q)).sum()):.4f}' for b,q in zip(base,P)),flush=True)
