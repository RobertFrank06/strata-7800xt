"""Everything at once for MIN minutes: three growing chats in turn, tool results of all sizes, pictures, other thinking levels, answers cut off halfway.

    MIN=9 SEED=1 python3 soak_mixed.py "ENV=V,--flag=V" [PICTURE...]      one line a minute; every chat has a code word that is asked again and again
"""
import sys,time,json,base64,urllib.request,os,glob,shutil,random,http.client,statistics as st
import restart_wait_lib as R
F=dict(x.split('=',1) for x in sys.argv[1].split(',') if x); PIC=sys.argv[2:]; MIN=float(os.environ.get('MIN','9')); rnd=random.Random(int(os.environ.get('SEED','1')))
card=max(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'),key=lambda f:int(open(f.replace('used','total')).read())); tot=int(open(card.replace('used','total')).read())>>20
free=lambda:tot-(int(open(card).read())>>20)
def rss():
    b=0
    for p in glob.glob('/proc/[0-9]*/cmdline'):
        try:
            a=open(p).read()
            if 'build-hip' in a and '--serve' in a: b=max(b,int(open(p.replace('cmdline','statm')).read().split()[1])*4>>10)
        except OSError: pass
    return b
SRC=''.join(f.read_text(errors='ignore').replace('<|','< ') for f in sorted((R.T/'serve').glob('*.py'))+sorted((R.ENGINE/'7800xt/bench').glob('*.py'))); pos=0
def text(n):
    global pos; t=SRC[pos:pos+n]; pos=(pos+n)%(len(SRC)-60000); return t
TOOLS=[{"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
def ask(m,n,level='none',cut=0):
    b={"model":"strata","stream":True,"stream_options":{"include_usage":True},"max_tokens":n,"temperature":0 if level=='none' else 1,"top_p":.95,"top_k":20,"messages":m,"tools":TOOLS,"reasoning_effort":level}
    if level=='none': b["chat_template_kwargs"]={"enable_thinking":False}
    t=time.time(); h=http.client.HTTPConnection('127.0.0.1',R.PORT,timeout=200); h.request('POST','/v1/chat/completions',json.dumps(b),{'Content-Type':'application/json'}); r=h.getresponse()
    if r.status!=200: raise RuntimeError(f'{r.status} {r.read()[:200]}')
    first=None; s=''; u={}; k=0
    for l in r:
        if not l.startswith(b'data: {'): continue
        d=json.loads(l[6:]); 
        if 'error' in d: raise RuntimeError(str(d)[:200])
        u=d.get('usage') or u; x=(d.get('choices') or [{}])[0].get('delta',{}); c=x.get('content') or x.get('reasoning_content') or x.get('reasoning')
        if c or x.get('tool_calls'): first=first or time.time()-t; k+=1; s+=x.get('content') or ''
        if cut and k>=cut: h.sock.close() if h.sock else None; r.close(); return first,None,s,u
    return first or time.time()-t,time.time()-t,s,u
c=R.config(dict(F)); v=c['vision']; v.update(max_tokens=2040,cpu_exe=v['exe'],exe=str(R.ENGINE/'build-vision/bin/strata-vision-hip'),gpu=True,elastic=True,elastic_mib=470,elastic_idle_s=60)
S=R.D/'mixed.spill'; c['args']+=['--conversation-spill-dir',str(S)]
W=['kiwi-4417','lotus-9026','amber-3385']; C=[[{"role":"system","content":R.SYS},{"role":"user","content":f"The code word of this chat is {w}. Say OK."},{"role":"assistant","content":"OK"}] for w in W]; TOP=[600000,200000,40000]
p,t=R.start(c,'mixed',1); print(f'ready {t:.1f} s, {free()} MiB free, engine {rss()} MiB of RAM',flush=True)
t0=time.time(); mark=t0; n=bad=err=cuts=pics=0; rd=[]; wr=[]; ws=[]; cur=0
try:
    ask(C[2]+[{"role":"user","content":"hi"}],5)
    while time.time()-t0<MIN*60:
        if rnd.random()<.25: cur=rnd.randrange(3)
        m=C[cur]
        if sum(len(str(x['content'])) for x in m)>TOP[cur]: C[cur]=m=m[:3]     # full: a new start, like after a compaction
        size=int(10**rnd.uniform(2.3,4.7)) if cur<2 else int(10**rnd.uniform(2.3,3.7)); a=rnd.random(); i=f'c{n}'; n+=1
        m+=[{"role":"assistant","content":"","tool_calls":[{"id":i,"type":"function","function":{"name":"read","arguments":json.dumps({"path":f"part{n}.py"})}}]},{"role":"tool","tool_call_id":i,"content":text(size)}]
        try:
            if a<.12 and cur==2 and PIC or a<.03 and PIC:
                b=base64.b64encode(open(rnd.choice(PIC),'rb').read()+bytes([n%250])).decode(); pics+=1
                _,_,s,_=ask(m+[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"+b}},{"type":"text","text":"What is in this picture? One sentence."}]}],60); m+=[{"role":"user","content":"Go on."},{"role":"assistant","content":s or 'OK'}]
            elif a<.25: ask(m,300,rnd.choice(['low','high','none']),cut=rnd.randrange(1,40)); cuts+=1; m+=[{"role":"assistant","content":"Stopped."}]
            elif a<.5:
                _,_,s,_=ask(m+[{"role":"user","content":"What is the code word of this chat? Only the word."}],20); ws.append(W[cur] in s)
                if not ws[-1]: bad+=1; print(f'  WRONG WORD in chat {cur}: {s!r}',flush=True)
                m+=[{"role":"assistant","content":"Go on."}]
            else:
                f,z,s,u=ask(m,rnd.choice([60,200,400]),rnd.choice(['none','none','low','high'])); k=u['prompt_tokens']-((u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
                rd.append((k,f)); 
                if u['completion_tokens']>50 and z>f: wr.append(u['completion_tokens']/(z-f))
                m+=[{"role":"assistant","content":s or 'Go on.'}]
        except Exception as x:
            err+=1; print('  ERROR',repr(x)[:250],flush=True); m.pop()
            if p.poll() is not None or err>5: break
        m+=[{"role":"user","content":"Read the next part."}]
        if time.time()-mark>60:
            mark=time.time(); print(f'{(mark-t0)/60:4.0f} min: {n} turns, chats {[sum(len(str(x["content"])) for x in y)//3300 for y in C]}K tokens, writes {st.median(wr or [0]):.0f} tok/s, reads {sum(k for k,_ in rd)/max(.01,sum(f for _,f in rd)):.0f} tok/s, {free()} MiB free, RAM {rss()} MiB, words {sum(ws)}/{len(ws)}, {pics} pictures, {cuts} cut off, {err} errors',flush=True); rd=[]; wr=[]
finally: R.stop(p); shutil.rmtree(S,ignore_errors=True)
print('done',n,'turns',bad,'wrong words',err,'errors')
