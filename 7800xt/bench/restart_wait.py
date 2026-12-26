"""Wait for the first word before and after an engine restart: a long chat continued, and a new chat with the same 12K-token instructions.

    python3 restart_wait.py NAME[:ENV=V,--flag=V,--flag=] ...      KB=N: size of the long chat (default 400)
"""
import sys,time,shutil
from restart_wait_lib import *
for arm in sys.argv[1:]:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KB=int(e.pop('KB','400')); SLEEP=float(e.pop('SLEEP','0'))
    c=config(e)
    S=D/f'{name}.spill'; shutil.rmtree(S,ignore_errors=True); c['args']+=['--conversation-spill-dir',str(S)]; H=chat(KB); Q={"role":"user","content":"What is the storage code for this project?"}
    p=None
    try:
        p,t=start(c,name,1); print(f'{name}: engine start {t:.1f} s'); show('new chat, nothing known',ask([{"role":"user","content":"Say hello."}])); r=ask(H+[Q]); show('long chat, first read',r); H2=H+[Q,{"role":"assistant","content":r[3]}]
        time.sleep(SLEEP); print(f'  stop {stop(p):.1f} s; saved {sum(f.stat().st_size for f in S.rglob("*") if f.is_file())/1e9 if S.exists() else 0:.2f} GB')
        p,t=start(c,name,2); print(f'  engine start {t:.1f} s'); show('long chat after the restart',ask(H2+[{"role":"user","content":"Which file did I show you first, and what was that code again?"}])); show('new chat after the restart',ask([{"role":"user","content":"Say goodbye."}]))
    finally:
        if p: stop(p)
        shutil.rmtree(S,ignore_errors=True)
