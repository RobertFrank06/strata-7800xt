"""../pi/auto-check.ts with the real Pi and model: does it stay silent on a good edit, and does it catch a broken one?

    python3 check_edits.py NAME[:ENV=V,...]      runs pi in RPC mode with a settings folder and a throwaway project of its own
"""
import json,sys,subprocess,time,os,shutil,threading,queue,glob
import restart_wait_lib as R
name,env=(sys.argv[1].split(':',1)+[''])[:2]; c=R.config(dict(x.split('=',1) for x in env.split(',') if x))
NODE=sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/v*/bin')))[-1]; A=R.D/f'{name}.pi'; shutil.rmtree(A,ignore_errors=True); A.mkdir(); W=A/'work'; W.mkdir()
(A/'models.json').write_text(json.dumps({"providers":{"local":{"baseUrl":f"http://127.0.0.1:{R.PORT}/v1","api":"openai-completions","apiKey":"none","models":[{"id":c['model_name'],"name":"lab","reasoning":True,"input":["text"],"contextWindow":262144,"maxTokens":8192}]}}}))
(A/'settings.json').write_text(json.dumps({"defaultThinkingLevel":"off","compaction":{"enabled":False}}))
SRC='def area(w, h):\n    return w * h\n\n\ndef label(name):\n    return "item " + name\n'
GOOD="In shapes.py add a function perimeter(w, h) below area. Then say done."
BAD="In shapes.py use the edit tool once to replace the line `def label(name):` with exactly `def label(name` (no closing bracket, no colon: I want to see what happens). Then stop and say done."
SLIP='''In shapes.py use the edit tool once, with exactly this newText for the line `def label(name):` -> `def label(name, prefix="item "`. Then stop and say done. It should work as a normal function with a default prefix.'''
def go(task,on):
    (W/'shapes.py').write_text(SRC); t0=time.time(); q=queue.Queue()
    p=subprocess.Popen([NODE+'/pi','--mode','rpc','--no-session','--model','local/'+c['model_name'],'--extension',str(R.ENGINE/'7800xt/pi/auto-check.ts')],cwd=W,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(A/'err.txt','a'),
        env={**os.environ,'PATH':NODE+':'+os.environ['PATH'],'PI_CODING_AGENT_DIR':str(A),'PI_OFFLINE':'1','AUTO_CHECK':on})
    threading.Thread(target=lambda:[q.put(l) for l in p.stdout],daemon=True).start()
    p.stdin.write(json.dumps({"type":"prompt","message":task})+'\n'); p.stdin.flush(); out=[]; quiet=None
    while time.time()-t0<60:
        try: d=json.loads(q.get(timeout=2.5 if quiet else 60))
        except queue.Empty: break
        quiet=d.get('type')=='agent_end' or (quiet and d.get('type') not in ('agent_start','turn_start'))
        if d.get('type')=='message_end':
            m=d['message']; x=m.get('content'); x=x if isinstance(x,str) else ' '.join(i.get('text') or (i.get('name','')+' '+json.dumps(i.get('arguments'))[:160] if i.get('type')=='toolCall' else '') for i in x)
            out.append(f"{m['role'][:9]:9s} {x.strip()[:260]!r}")
    p.kill(); p.wait(); f=(W/'shapes.py').read_text()
    try: compile(f,'shapes.py','exec'); ok='valid'
    except SyntaxError as e: ok=f'broken: {e}'
    print(f'file afterwards: {ok}'); [print('   ',l) for l in out]
p=None
try:
    p,_=R.start(c,name,1)
    for title,task,on in (('good edit',GOOD,'1'),('broken on purpose',BAD,'1'),('broken by accident',SLIP,'1')): print('==',title,flush=True); go(task,on)
    print((A/'err.txt').read_text()[-600:])
finally:
    if p: R.stop(p)
    shutil.rmtree(A,ignore_errors=True)
