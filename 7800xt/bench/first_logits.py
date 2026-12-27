"""Do two settings give the same first token?  Raw scores of the first token on the same prompts, compared with the first arm (KL, best token).

    python3 first_logits.py NAME[:ENV=V,...] NAME2:...      TURNS=N tool results in one chat (5); START=KB of chat before them (10)
The answers of the first arm are not put into the chat, so every arm sees the same prompts.
"""
import sys,os,json,numpy as np
args=sys.argv[1:]; sys.argv=sys.argv[:1]
import speed_agent as A, speed_long as L, restart_wait_lib as R
SIZES=[600,6000,1500,300,4000,2500,900,300,8000,1500][:int(os.environ.get('TURNS','5'))]
TEXT=''.join(f.read_text(errors='ignore').replace('<|','< ') for f in L.FILES[20:]); base=None
for arm in args:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); A.TEMP=0.0; A.HIST=[]
    for f in R.D.glob(f'{name}.logits.*'): f.unlink()
    e['STRATA_DUMP_FIRST_LOGITS']=str(R.D/f'{name}.logits'); c=R.config(e); S=R.D/f'{name}.spill'; c['args']+=['--conversation-spill-dir',str(S)]; p,_=R.start(c,name,1); txt=[]
    try:
        m=[A.U('Chat 0.')]+L.history(int(os.environ.get('START','10'))); at=0
        for i,n in enumerate(SIZES):
            m+=[A.U('What does this part do? Two sentences.'),A.call(500+i,'read',{'path':f'part{i}.py'}),A.res(500+i,TEXT[at:at+n])]; at+=n
            txt.append((A.ask(m,0,7,40)['choices'][0]['message'].get('content') or '')[:90])
    finally:
        R.stop(p); __import__('shutil').rmtree(S,ignore_errors=True)
    fs=sorted(R.D.glob(f'{name}.logits.*'),key=lambda f:int(f.suffix[1:]))[-len(SIZES):]; X=[np.fromfile(f,np.float32).astype(np.float64) for f in fs]
    P=[x-x.max()-np.log(np.exp(x-x.max()).sum()) for x in X]; base=base or P
    print(name,' '.join(f'KL {float((np.exp(b)*(b-q)).sum()):.4f}{"" if b.argmax()==q.argmax() else " OTHER TOKEN"}' for b,q in zip(base,P)),flush=True)
    for t in txt: print('    ',repr(t))
