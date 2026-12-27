"""Writing speed on a recorded Pi session: continue it at several places, with the sampling Pi uses.  Everything stays on this machine.

    python3 replay_session.py NAME[:ENV=V,--flag=V,N=places,TOK=tokens,TEMP=t,MAXCTX=tokens] SESSION.jsonl
"""
import sys
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); N=int(e.pop('N','12')); TOK=int(e.pop('TOK','500')); TEMP=float(e.pop('TEMP','1')); MAXC=int(e.pop('MAXCTX','230000')); c=config(e)
E=[json.loads(l) for l in open(sys.argv[2],errors='ignore') if l.strip()]
msgs=[]; tools={}; sys_txt=[]; pts=[]; sect={}
tx=lambda x:x if isinstance(x,str) else '\n'.join(y.get('text','') for y in x or [] if y.get('type')=='text')
for x in E:
    if x.get('type')=='compaction': break
    m=x.get('message')
    if x.get('type')!='message' or not m: continue
    r=m['role']
    if r=='system':
        if not msgs:
            sect.update(m.get('sections') or {}); tools.update({t['name']:t for t in m.get('toolsAdded') or []}); sys_txt.append(tx(m['content']))
    elif r=='user': msgs.append({"role":"user","content":tx(m['content']) or '(picture)'})
    elif r=='toolResult': msgs.append({"role":"tool","tool_call_id":m['toolCallId'],"content":tx(m['content']) or '(picture)'})
    elif r=='assistant' and m.get('stopReason')!='aborted':
        u=m['usage']; n=u['input']+u['cacheRead']
        if u['output']>250 and n<MAXC: pts.append((n,len(msgs)))
        a={"role":"assistant","content":tx([y for y in m['content'] if y['type']=='text']),"reasoning_content":'\n'.join(y.get('thinking','') for y in m['content'] if y['type']=='thinking')}
        tc=[{"id":y['id'],"type":"function","function":{"name":y['name'],"arguments":json.dumps(y['arguments'])}} for y in m['content'] if y['type']=='toolCall']
        if tc: a['tool_calls']=tc
        msgs.append(a)
head={"role":"system","content":'\n\n'.join([s for s in sys_txt if s]+[v for v in sect.values() if v])}; T_=[{"type":"function","function":{k:t[k] for k in('name','description','parameters')}} for t in tools.values()]
pts=[pts[i*len(pts)//N] for i in range(N)]; p=None
try:
    p,_=start(c,name,1); tot=[0,0]
    for n,k in pts:
        b={"model":"strata","stream":True,"stream_options":{"include_usage":True},"max_tokens":TOK,"messages":[head]+msgs[:k],"tools":T_,"reasoning_effort":"high","temperature":TEMP,"top_p":.95,"top_k":20,"seed":7}
        t=time.time(); f=None; u={}
        for l in urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600):
            if not l.startswith(b'data: {'): continue
            d=json.loads(l[6:]); u=d.get('usage') or u; de=(d.get('choices') or [{}])[0].get('delta') or {}
            if f is None and any(de.get(q) for q in('content','reasoning_content','tool_calls')): f=time.time()
        o=u.get('completion_tokens',0); w=time.time()-(f or t); tot[0]+=o; tot[1]+=w
    log=open(D/f'{name}.1.engine.log',errors='ignore').read(); r=re.findall(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms.*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)',log)
    W=[int(x) for x in re.findall(r'lookup chain: \d+ of (\d+) windows',log)]
    W=W if len(W)==len(r) else [0]*len(r)
    for x,w in zip(r,W): print(f'  {int(x[5])/max(1,w):5.1f} ms a step, {int(x[4])/max(1,w):4.2f} tokens a step   chat {x[0]:>6s}  read {x[2]:>6s} in {int(x[3])/1000:6.2f} s   wrote {x[4]:>4s} at {float(x[6]):5.0f} tok/s   drafts {100*int(x[7])/max(1,int(x[8])):3.0f}%')
    g=sum(int(x[4]) for x in r); ms=sum(int(x[5]) for x in r); print(f'{name}: {1000*g/ms:.0f} tok/s over {g} tokens, drafts accepted {100*sum(int(x[7]) for x in r)/sum(int(x[8]) for x in r):.0f}%')
finally:
    if p: stop(p)
