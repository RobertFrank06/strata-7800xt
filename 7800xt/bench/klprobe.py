"""Answer check: questions with known answers and long-prompt lookups.

    python3 quality.py NAME[:ENV=V,ENV=V] ...   one engine start per NAME; needs terminal/strata-qwen4-35b-a3b-ud-q4_k_xl.json (start.sh --config-only)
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
S={'code':[("Write a Python function that merges overlapping intervals, with type hints and a few asserts.",0),("Implement a binary search tree in Python with insert, search, delete and in-order traversal.",0)],
   'edit':[("Add a `restock_report(self, minimum)` method returning items below the minimum, and return the complete updated class.\n```python\n"+CODE+"```",0)],
   'math':[("A tank fills through pipe A in 6 hours and pipe B in 4 hours, and drains through pipe C in 12 hours. All three are open. How long until it is full? Show each step.",0),("Find all real x with x^4 - 5x^2 + 4 = 0 and prove there are no others.",0)],
   'think':[("Write a Python function that returns the longest palindromic substring in O(n^2).",1),("How many positive integers below 1000 are divisible by 7 but not by 5?",1)],
   'chat':[("Explain in detail how a refrigerator works, for a curious teenager.",0),("Write a short story about a lighthouse keeper who finds a message in a bottle.",0)]}
def ask(p,th,seed,n=None):
    n=n or LEN
    b={"model":"strata","stream":False,"max_tokens":n,"temperature":TEMP,"top_p":0.95,"top_k":20,"seed":seed,"messages":[{"role":"user","content":p}]}
    if not th: b.update({"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":False}})
    r=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(r,timeout=90))
for arm in sys.argv[1:]:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x)
    wrap=e.pop('WRAP','none'); TEMP=float(e.pop('TEMP','0')); LEN=int(e.pop('LEN','400'))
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
        import random,glob,time as _t
        R=random.Random(11); F=[]
        import os
        lib=os.path.dirname(os.__file__)
        for g in (lib+'/*.py','/usr/share/doc/**/*.md','/usr/share/doc/**/README*','/usr/share/licenses/spdx/*.txt','/usr/share/doc/**/*.txt'):
            c=sorted(x for x in glob.glob(g,recursive=True) if os.path.isfile(x) and 8000<os.path.getsize(x)<400000 and not x.endswith('.gz')); R.shuffle(c); F+=c[:40]
        P=[]
        while len(P)<600:
            t=open(R.choice(F),errors='ignore').read(); a=R.randrange(0,max(1,len(t)-1600)); x=t[a:a+R.randrange(500,1500)].rstrip()
            k=max(x.rfind(' '),x.rfind(chr(10))); x=x[:k].strip()
            if len(x)>200: P.append(x)
        O=[]; bad=0
        for x in P:
            b={"model":"strata","stream":False,"max_tokens":1,"temperature":0,"logprobs":True,"top_logprobs":20,"continue_final_message":True,"add_generation_prompt":False,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":False},
               "messages":[{"role":"user","content":"Continue the text."},{"role":"assistant","content":x}]}
            r=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'})
            try: O.append({repr(q.get('bytes') or q['token']):q['logprob'] for q in json.load(urllib.request.urlopen(r,timeout=60))['choices'][0]['logprobs']['content'][0]['top_logprobs']})
            except Exception as ex:
                O.append(None); bad+=1
                if bad==1: print('first failure',ex, getattr(ex,'read',lambda:b'')()[:300])
        (D/f'{name}.kl.json').write_text(json.dumps(O)); print(name,'positions',len(O)-bad,'failed',bad,flush=True)
    finally:
        pr.terminate()
        try: pr.wait(60)
        except subprocess.TimeoutExpired: pr.kill()
        time.sleep(2)
