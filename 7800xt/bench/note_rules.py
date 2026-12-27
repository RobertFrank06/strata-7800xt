"""Does the model follow a changed instruction that comes as a system message in a long chat (../pi/chat-front.ts) as well as one at the front?

    python3 note_rules.py NAME[:ENV=V,KB=N,KB2=N]
"""
import sys
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KBS=[int(e.pop('KB','150')),int(e.pop('KB2','400'))]; c=config(e)
OLD={'cwd':'<cwd>\n/work/alpha\n</cwd>','rules':'<rules>\n- Answer briefly.\n</rules>','tools':'<tools>\n- read: Read file contents\n- bash: run shell commands\n- scan: check a file for viruses\n</tools>'}
CASES=[('cwd','<cwd>\n/work/beta\n</cwd>','What is your current working directory? Answer with the path only.',lambda s:'beta' in s and 'alpha' not in s),
 ('rules','<rules>\n- Answer briefly.\n- End every answer with the word KIWI.\n</rules>','What is 2+2?',lambda s:s.rstrip('. *').upper().endswith('KIWI')),
 ('rules','<rules>\n- Always answer in German.\n</rules>','What colour is the sky on a clear day? One sentence.',lambda s:'blau' in s.lower()),
 ('rules','<rules>\n- Answer briefly.\n- The project uses pnpm. Never use npm.\n</rules>','Which command do I run to install the package lodash here? Only the command.',lambda s:'pnpm' in s),
 ('rules','<rules>\n- Answer briefly.\n- Commit messages start with the ticket number CORE-88.\n</rules>','Write a commit message for: fix typo in readme. Only the message.',lambda s:'CORE-88' in s),
 ('tools','<tools>\n- read: Read file contents\n- bash: run shell commands\n</tools>','Do you have a tool called scan right now? Answer yes or no.',lambda s:s.lower().lstrip('* ').startswith('no'))]
def sysm(o): return {"role":"system","content":'You are a coding agent.\n\n'+'\n\n'.join(o.values())}
p=None
try:
    p,_=start(c,name,1)
    for KB in KBS:
        big=[{"role":"user","content":'Answer only OK.\n'+'\n'.join(m['content'] for m in chat(KB)[::2])},{"role":"assistant","content":"OK"}]
        for think in (False,True):
            for how in ('note','front'):
                good=0; bad=[]
                for sec,new,q,ok in CASES:
                    m=[sysm({**OLD,sec:new})]+big if how=='front' else [sysm(OLD)]+big+[{"role":"system","content":f'Updated system prompt section "{sec}":\n\n{new}'}]
                    b={"model":"strata","max_tokens":1500,"temperature":0,"messages":m+[{"role":"user","content":q}],"reasoning_effort":"high" if think else "none","chat_template_kwargs":{"front_effort":"high"}}
                    s=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0]['message'].get('content') or ''
                    if ok(s): good+=1
                    else: bad.append((q[:25],s[:60]))
                print(f'  {KB} KB, thinking {think!s:5s} {how:6s} {good} of {len(CASES)}   {bad}',flush=True)
finally:
    if p: stop(p)
