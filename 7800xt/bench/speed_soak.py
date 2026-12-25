"""Endurance test: the tasks of speed_agent.py over and over on one engine for MIN=N minutes, the chat growing by 20 KB a pass up to CTX KB.

    python3 speed_soak.py NAME[:ENV=V,ENV=V] ...   one engine start per NAME; CTX=N puts N KB of code in the chat first; needs terminal/strata-qwen4-35b-a3b-ud-q4_k_xl.json (start.sh --config-only)
"""
import json,sys,subprocess,time,urllib.request,socket,pathlib,os,re
ENGINE=pathlib.Path(__file__).resolve().parents[2]; D=ENGINE/'7800xt/bench/out'; D.mkdir(exist_ok=True); T=ENGINE/'terminal'
base=json.load(open(T/'strata-qwen4-35b-a3b-ud-q4_k_xl.json')); base['env']['STRATA_DECODE_TIMING']='1'; base['host']='127.0.0.1'; PORT=8097
CODE='''class Inventory:
    def __init__(self):
        self.items = {}
    def add(self, name, qty, price):
        if name in self.items:
            self.items[name]["qty"] += qty
        else:
            self.items[name] = {"qty": qty, "price": price}
    def remove(self, name, qty):
        if name not in self.items:
            raise KeyError(name)
        if self.items[name]["qty"] < qty:
            raise ValueError("not enough stock")
        self.items[name]["qty"] -= qty
        if self.items[name]["qty"] == 0:
            del self.items[name]
    def total(self):
        return sum(i["qty"] * i["price"] for i in self.items.values())
'''
def fn(n,d,**p): return {"type":"function","function":{"name":n,"description":d,"parameters":{"type":"object","properties":{a:{"type":"string"} for a in p},"required":list(p)}}}
TOOLS=[fn("read","Read a file",path=1),fn("bash","Run a shell command",command=1),fn("edit","Replace exact text in a file",path=1,oldText=1,newText=1),fn("write","Write a whole file",path=1,content=1)]
SYS="You are a coding agent working in the user's project. Use the tools to read, edit, write files and run commands. Be concise."
def call(i,n,a): return {"role":"assistant","content":"","tool_calls":[{"id":f"c{i}","type":"function","function":{"name":n,"arguments":json.dumps(a)}}]}
def res(i,c): return {"role":"tool","tool_call_id":f"c{i}","content":c}
U=lambda s:{"role":"user","content":s}
READ=[call(1,"read",{"path":"inventory.py"}),res(1,CODE)]
S={'edit':[([U("In inventory.py, make remove() log a warning with the logging module when stock falls below 5. Edit the file.")]+READ,0),([U("Add type hints to every method in inventory.py. Edit the file.")]+READ,0)],
   'write':[([U("Write tests/test_inventory.py with pytest tests for every method of inventory.py.")]+READ,0),([U("Write a small argparse CLI in cli.py that uses Inventory from inventory.py: add, remove, total.")]+READ,0)],
   'debug':[([U("Tests fail. Fix the bug.")]+READ+[call(2,"bash",{"command":"pytest -q"}),res(2,"FAILED tests/test_inventory.py::test_add_price - assert 10.0 == 12.0\nE  add('bolt',5,1.0); add('bolt',5,1.4) should use the average price\n1 failed, 4 passed")],1)],
   'summary':[([U("Read inventory.py and explain what it does and what could go wrong.")]+READ,0)]}
def history(kb):   # CTX=N: N KB of this repository's Python files, read earlier in the same chat
    m=[]; left=kb*1000; i=100
    for f in sorted((T/'serve').glob('*.py'),key=lambda p:p.name):
        if left<=0: break
        t=f.read_text(errors='ignore')[:min(left,24000)]; left-=len(t); i+=1
        m+=[U(f'Read serve/{f.name}.'),call(i,'read',{'path':f'serve/{f.name}'}),res(i,t),{'role':'assistant','content':f'I have read serve/{f.name}.'}]
    return m
def ask(p,th,seed,n=None):
    p=HIST+p
    b={"model":"strata","stream":False,"max_tokens":n or LEN,"temperature":TEMP,"top_p":0.95,"top_k":20,"seed":seed,"tools":TOOLS,"messages":[{"role":"system","content":SYS}]+p}
    if not th: b.update({"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":False}})
    r=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(r,timeout=400))
for arm in sys.argv[1:]:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x)
    wrap=e.pop('WRAP','none'); TEMP=float(e.pop('TEMP','0.6')); LEN=int(e.pop('LEN','400')); SEED=int(e.pop('SEED','7')); TOP=int(e.pop('CTX','200')); MIN=float(e.pop('MIN','12')); HIST=[]
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',8080))==0: sys.exit('port 8080 in use: live server running, stopping')
    c=json.loads(json.dumps(base)); c['port']=PORT; c['log']=str(D/f'{name}.engine.log'); 
    for k in [k for k in e if k.startswith('--')]:   # --flag=value: replaces an engine option
        v=e.pop(k); g=c['draft_args'] if k in c['draft_args'] or k.startswith(('--mtp','--draft','--spec')) else c['args']
        if k in g: g[g.index(k)+1]=v
        else: g+=[k,v]
    c['env'].update(e)
    if wrap!='none': c['exe']=str(D/wrap)
    f=D/f'{name}.json'; f.write_text(json.dumps(c,indent=1)); pathlib.Path(c['log']).unlink(missing_ok=True)
    pr=subprocess.Popen([str(T/'.venv/bin/python'),'serve/server.py','--engine','strata','--config',str(f),'--port',str(PORT)],cwd=T,stdout=open(D/f'{name}.server.log','w'),stderr=subprocess.STDOUT)
    try:
        t0=time.time()
        while time.time()-t0<100:
            if pr.poll() is not None: raise SystemExit(f'{name}: server exited, see log')
            try:
                if json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health',timeout=3)).get('loaded'): break
            except OSError: pass
            time.sleep(1)
        ask(S['write'][0][0],0,1,200); out={}; o=f'{name:12s}'; N=M=0
        import glob
        vram=lambda: max(int(open(p).read()) for p in glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'))//2**20
        rss=lambda: sum(int(l.split()[1]) for p in glob.glob('/proc/[0-9]*/status') for t in [open(p).read()] if t.startswith('Name:\tstrata\n') for l in t.splitlines() if l.startswith('VmRSS'))//1024
        t0=time.time(); r=0
        while time.time()-t0<MIN*60:
            HIST=history(min(TOP,(r%11)*20)); N=M=0; empty=0; big=0
            for k,ps in S.items():
                for i,(p,th) in enumerate(ps):
                    a=ask(p,th,SEED+97*r+i); t=a['timings']; N+=t['predicted_n']; M+=t['predicted_ms']; big=max(big,t.get('prompt_n',0)+t.get('cache_n',0))
                    m=a['choices'][0]['message']; empty+=not (m.get('content') or m.get('tool_calls') or m.get('reasoning_content'))
            r+=1; print(f'{name} pass {r:3d} {time.time()-t0:5.0f}s prompt {big:6d} {1000*N/M:6.1f} tok/s vram {vram()} MiB ram {rss()} MiB empty {empty}',flush=True)
    finally:
        pr.terminate()
        try: pr.wait(60)
        except subprocess.TimeoutExpired: pr.kill()
        time.sleep(2)
