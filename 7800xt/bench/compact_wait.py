"""How long Pi's compaction takes, with its own summary request and with ../pi/fast-compaction.ts, on one engine start.

    python3 compact_wait.py NAME[:ENV=V,--flag=V,--flag=]      ONLY=own+fast+fast8 (fast8: the user types 8 s after it); runs pi in RPC mode with a settings folder of its own; KB=N: size of the chat (300)
"""
import json,sys,subprocess,time,os,shutil,threading,queue,socket,glob
import restart_wait_lib as R
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KB=int(e.pop('KB','300')); ONLY=e.pop('ONLY','own+fast+fast8').split('+')
c=R.config(e); S=R.D/f'{name}.spill'; shutil.rmtree(S,ignore_errors=True); c['args']+=['--conversation-spill-dir',str(S)]
NODE=sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/v*/bin')))[-1]; A=R.D/f'{name}.pi'; shutil.rmtree(A,ignore_errors=True); A.mkdir()
(A/'models.json').write_text(json.dumps({"providers":{"local":{"baseUrl":f"http://127.0.0.1:{R.PORT}/v1","api":"openai-completions","apiKey":"none","models":[{"id":c['model_name'],"name":"lab","reasoning":True,"input":["text"],"contextWindow":262144,"maxTokens":8192}]}}}))
(A/'settings.json').write_text(json.dumps({"defaultThinkingLevel":"high","compaction":{"enabled":False}}))
FACTS=["The release must stay compatible with Python 3.9.","The deploy key folder is /srv/kiwi-7391.","We decided to keep the retry limit at 17 because the gateway drops slower clients.","The bug to fix next is in parse_ranges(), it loses the last range."]
class Pi:
    def __init__(s,ext):
        s.p=subprocess.Popen([NODE+'/pi','--mode','rpc','--no-session','--model','local/'+c['model_name']]+(['--extension',str(R.ENGINE/'7800xt/pi/fast-compaction.ts')] if ext else []),cwd=A,env={**os.environ,'PATH':NODE+':'+os.environ['PATH'],'PI_CODING_AGENT_DIR':str(A),'FAST_COMPACTION_DEBUG':'1','PI_OFFLINE':'1'},stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(R.D/f'{name}.pi.log','a'),text=True); s.q=queue.Queue()
        threading.Thread(target=lambda:[s.q.put(l) for l in s.p.stdout],daemon=True).start()
    def do(s,cmd,until,t=240):
        a=time.time(); first=None; text=''; s.p.stdin.write(json.dumps(cmd)+'\n'); s.p.stdin.flush()
        while True:
            d=json.loads(s.q.get(timeout=t))
            if d.get('type')=='message_update' and first is None: first=time.time()-a
            if d.get('type')=='message_end' and d['message'].get('role')=='assistant': text=' '.join(x.get('text','') for x in d['message']['content'] if x.get('type')=='text'); 
            if d.get('type')=='response' and d.get('success') is False: sys.exit(f'pi: {d}')
            if until(d): return time.time()-a,first,text,d
end=lambda d:d.get('type')=='agent_end'
H=R.chat(KB)[::2]; k=max(1,len(H)//4); p=None
try:
    p,t=R.start(c,name,1)
    for kind in ONLY:
        pi=Pi(kind.startswith('fast'))
        for i in range(4): pi.do({"type":"prompt","message":(f"Test {kind}. " if i==0 else "")+FACTS[i]+"\nDo not use tools. Read this and answer only OK.\n"+'\n'.join(m['content'] for m in H[i*k:(i+1)*k])},end)
        t,_,_,d=pi.do({"type":"compact"},lambda d:d.get('type')=='response' and d.get('command')=='compact'); x=d['data']; u=x.get('usage') or {}
        time.sleep(float(kind[4:] or 0) if kind.startswith('fast') else 0)
        q=pi.do({"type":"prompt","message":"Do not use tools. From our conversation: the Python version, the deploy key folder, the retry limit and the function with the bug?"},end)
        print(f"{kind:5s} compaction {t:5.1f} s  (chat {x['tokensBefore']}, read {u.get('input')}, remembered {u.get('cacheRead')}, written {u.get('output')}; summary {len(x['summary'])} characters)  next answer starts after {q[1]:.1f} s; facts {sum(w in q[2] for w in ('3.9','kiwi-7391','17','parse_ranges'))}/4",flush=True); pi.p.kill()
        (R.D/f'{name}.{kind}.summary.md').write_text(x['summary'])
finally:
    if p: R.stop(p)
    shutil.rmtree(S,ignore_errors=True); shutil.rmtree(A,ignore_errors=True)
