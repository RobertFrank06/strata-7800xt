"""Changing the thinking level in a long chat, in real Pi: how long does the chat take to go on, and does the level work?

    python3 level_change.py NAME[:ENV=V,--flag=V,KB=N]      KB=N: size of the chat (default 280); once without and once with ../pi/chat-front.ts
"""
import sys,shutil,glob,threading,queue
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KB=int(e.pop('KB','280'))
c=config(e); S=D/f'{name}.spill'; shutil.rmtree(S,ignore_errors=True); c['args']+=['--conversation-spill-dir',str(S)]
N=sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/v*/bin')))[-1]; A=D/f'{name}.pi'; shutil.rmtree(A,ignore_errors=True); A.mkdir(); (A/'extensions').mkdir(); p=None
(A/'settings.json').write_text(json.dumps({"defaultThinkingLevel":"high"}))
(A/'models.json').write_text(json.dumps({"providers":{"local":{"baseUrl":f"http://127.0.0.1:{PORT}/v1","api":"openai-completions","apiKey":"none","models":[{"id":'qwen4-35b-a3b-ud-q4_k_xl',"name":"lab","reasoning":True,"input":["text"],"contextWindow":262144,"maxTokens":8192}]}}}))
Q='Is %d a prime number? Work it out. No tools.'
try:
    p,_=start(c,name,1)
    for on in (False,True):
        print('with chat-front.ts' if on else 'as Pi does it',flush=True); shutil.rmtree(A/'sessions',ignore_errors=True)
        def pi_start(*extra):
            global pi,q
            q=queue.Queue(); pi=subprocess.Popen([N+'/pi','--mode','rpc','--model','local/qwen4-35b-a3b-ud-q4_k_xl',*extra,*(['--extension',str(ENGINE/'7800xt/pi/chat-front.ts')] if on else [])],cwd=A,env={**os.environ,'PATH':N+':'+os.environ['PATH'],'PI_CODING_AGENT_DIR':str(A)},stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True); threading.Thread(target=lambda o,q:[q.put(l) for l in o],args=(pi.stdout,q),daemon=True).start()
        def send(d,end):
            pi.stdin.write(json.dumps(d)+'\n'); pi.stdin.flush(); u=None; think=0; first=None; t=time.time()
            while True:
                d=json.loads(q.get(timeout=300)); m=d.get('message') or {}
                if d.get('type')=='message_update' and first is None: first=time.time()-t
                if d.get('type')=='message_end' and m.get('role')=='assistant': u=m['usage']; think+=sum(len(y.get('thinking','')) for y in m['content'])
                if d.get('type')==end: return first,u,think
        pi_start(); steps=[('high',f'Test {on}. Answer only OK, no tools.\n'+'\n'.join(m['content'] for m in chat(KB)[::2])),('high',Q%1003),('low',Q%1007),('off',Q%1009),('high',Q%1013),('medium',Q%1027),('restart',''),('medium',Q%1037),('low',Q%1043)]
        for lv,x in steps:
            if lv=='restart': pi.terminate(); pi.wait(); pi_start('--continue'); print('  Pi started again'); continue
            send({"type":"set_thinking_level","level":lv},'response'); f,u,th=send({"type":"prompt","message":x},'agent_settled')
            print(f"  {lv:7s} first word {f:6.2f} s   read {u['input']:6d} remembered {u['cacheRead']:6d}   thinking {th:5d} characters",flush=True)
        pi.terminate(); pi.wait()
finally:
    if p: stop(p)
    shutil.rmtree(S,ignore_errors=True); shutil.rmtree(A,ignore_errors=True)
