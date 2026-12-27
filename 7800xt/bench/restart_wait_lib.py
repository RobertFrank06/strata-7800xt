"""Shared by restart_wait.py and compact_wait.py: start and stop a lab engine, a long chat, the wait for the first word."""
import json,sys,subprocess,time,urllib.request,socket,pathlib,re,shutil,os
ENGINE=pathlib.Path(__file__).resolve().parents[2]; D=ENGINE/'7800xt/bench/out'; T=ENGINE/'terminal'; PORT=8097
base=json.load(open(T/'strata-qwen4-35b-a3b-ud-q4_k_xl.json')); base['host']='127.0.0.1'
SYS="You are a coding agent. Answer in one short sentence.\n\n# Project notes\n"+(ENGINE/'docs/DETAILS.md').read_text().replace('<|','< ')[:42000]
def chat(kb):
    m=[]; left=kb*1000
    for f in sorted((T/'serve').glob('*.py')):
        if left<=0: break
        t=f.read_text(errors='ignore').replace('<|','< ')[:min(left,24000)]; left-=len(t)
        m+=[{"role":"user","content":f"Here is {f.name}:\n{t}"},{"role":"assistant","content":f"I have read {f.name}."}]
    m[2]["content"]="Remember: the storage code for this project is 7391-kiwi.\n"+m[2]["content"]; return m
def ask(m,n=60):
    b={"model":"strata","stream":True,"stream_options":{"include_usage":True},"max_tokens":n,"temperature":0,"messages":[{"role":"system","content":SYS}]+m,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":False}}
    r=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}); t=time.time(); first=None; s=''; u={}
    for l in urllib.request.urlopen(r,timeout=300):
        if not l.startswith(b'data: {'): continue
        d=json.loads(l[6:]); u=d.get('usage') or u; c=(d.get('choices') or [{}])[0].get('delta',{}).get('content')
        if c: first=first or time.time()-t; s+=c
    return first or -1,u.get('prompt_tokens'),(u.get('prompt_tokens_details') or {}).get('cached_tokens'),s.strip()
def start(c,name,k):
    c['log']=str(D/f'{name}.{k}.engine.log'); pathlib.Path(c['log']).unlink(missing_ok=True); f=D/f'{name}.json'; f.write_text(json.dumps(c)); t=time.time()
    p=subprocess.Popen([str(T/'.venv/bin/python'),*(['serve/server.py'] if os.environ.get('RUN')=='script' else ['-m','serve.server']),'--engine','strata','--config',str(f),'--port',str(PORT)],cwd=T,stdout=open(D/f'{name}.{k}.server.log','w'),stderr=subprocess.STDOUT)
    while time.time()-t<120 and p.poll() is None:
        try:
            if json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health',timeout=3)).get('loaded'): return p,time.time()-t
        except OSError: pass
        time.sleep(.02)
    p.kill(); sys.exit('engine did not start')
def stop(p):
    t=time.time(); p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill()
    return time.time()-t
def show(w,r): print(f"  {w:34s} first word after {r[0]:6.2f} s   chat {r[1]} tokens, {r[2]} remembered   {r[3][:90]!r}",flush=True)
def config(e):
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',8080))==0: sys.exit('port 8080 in use: live server running, stopping')
    c=json.loads(json.dumps(base)); c['port']=PORT
    for k in [k for k in e if k.startswith('--')]:
        v=e.pop(k); g=c['draft_args'] if k in c['draft_args'] else c['args']
        if k in g: g[g.index(k)+1]=v
        else: g+=[k]+([v] if v else [])
    for k in [k for k in e if k.startswith('cfg.')]: c[k[4:]]=json.loads(e.pop(k))   # an option of the server, for example cfg.think_eos_ban=true
    if os.environ.get('EXE'): c['exe']=os.environ['EXE']   # a wrapper around the engine, for example a profiler
    c['env'].update(e); return c
