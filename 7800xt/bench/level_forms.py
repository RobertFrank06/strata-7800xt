"""How much does the model think, with the thinking level where the template puts it, or changed by a message in a long chat?

    python3 level_forms.py NAME[:ENV=V,KB=N]
"""
import sys,statistics
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KB=int(e.pop('KB','60')); ONLY=e.pop('ONLY',''); c=config(e)
SY='You are a coding agent. Answer the user.'
Q=['A farmer has 17 sheep, buys 3 times as many, sells a third of all, then 5 run away. How many are left?','Write a Python function that merges overlapping intervals. Only the function.','Which is larger: 2^30 or 10^9? Say by how much.','What is wrong with this code: for i in range(len(a)): if a[i]==0: a.pop(i)','Is 1001 prime?','Name three ways to make a SQL query with OFFSET 100000 faster.','What is the last digit of 7^222?','A train leaves at 14:50 and arrives at 17:15 with a 20 minute stop. How long does it move?']
def think(system,msgs,effort,q):
    b={"model":"strata","stream":True,"max_tokens":6000,"temperature":0,"messages":[{"role":"system","content":system}]+msgs+[{"role":"user","content":q}],"reasoning_effort":effort[-1],**({"chat_template_kwargs":{"front_effort":effort[0]}} if len(effort)>1 else {})}
    n=0; r=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'})
    for l in urllib.request.urlopen(r,timeout=300):
        if l.startswith(b'data: {'): n+=len(((json.loads(l[6:]).get('choices') or [{}])[0].get('delta') or {}).get('reasoning_content') or '')
    return n
p=None
try:
    p,_=start(c,name,1); big=[{"role":"user","content":'Answer only OK.\n'+'\n'.join(m['content'] for m in chat(KB)[::2])},{"role":"assistant","content":"OK"}]
    note=lambda k,role:[{"role":role,"content":f'Reasoning effort is set to {k}.'}]
    LV={'max':'xhigh','medium':'high','low':'low','none':'off'}
    arms=[(f'{k}: template',big,(k,),None) for k in LV]+[(f'{a} -> {b}: system message',big+note(LV[b],'system'),(a,b),None) for a,b in (('max','low'),('medium','low'),('max','medium'),('low','medium'),('low','max'),('medium','max'),('max','none'),('low','none'))]
    for w,m,k,_ in [a for a in arms if ONLY in a[0]]:
        n=[think(SY,m,k,q) for q in Q]; print(f'  {w:32s} thinking characters: median {statistics.median(n):6.0f}  sum {sum(n):6d}   {n}',flush=True)
finally:
    if p: stop(p)
