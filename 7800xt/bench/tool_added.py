"""A tool switched on in the middle of a long chat, in real Pi: is it used correctly, and how long does the chat take to go on?

    python3 tool_added.py NAME[:ENV=V,--flag=V,KB=N]      KB=N: size of the chat (default 280); once without and once with ../pi/chat-front.ts
    LATE_MORE=60 python3 tool_added.py ...                60 other tools (100,000 characters) come with it, and one of them is asked for
"""
import sys,shutil,glob,threading,queue
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KB=int(e.pop('KB','280'))
c=config(e); S=D/f'{name}.spill'; shutil.rmtree(S,ignore_errors=True); c['args']+=['--conversation-spill-dir',str(S)]
N=sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/v*/bin')))[-1]; A=D/f'{name}.pi'; shutil.rmtree(A,ignore_errors=True); A.mkdir(); NOTES=A/'notes'
(A/'models.json').write_text(json.dumps({"providers":{"local":{"baseUrl":f"http://127.0.0.1:{PORT}/v1","api":"openai-completions","apiKey":"none","models":[{"id":'qwen4-35b-a3b-ud-q4_k_xl',"name":"lab","reasoning":True,"input":["text"],"contextWindow":262144,"maxTokens":8192}]}}}))
X=['--extension',str(ENGINE/'7800xt/bench/late_tool.ts')]; p=None
JOBS=[('switch it on and save','Call enable_notes. Then save a note with the title Codes, the body {"code": "7391-kiwi", "tries": 17} and priority 2.'),('save a second one','Save another note: title 42, body true, priority 5.'),('a plain question','What is the storage code for this project? Answer in one sentence, no tools.')]
if os.environ.get('LATE_MORE'): JOBS.append(('one of the others','Use the right tool to rename the printer "Attic" to "Cellar".'))
try:
    p,_=start(c,name,1)
    for on in (False,True):
        NOTES.write_text(''); q=queue.Queue(); print('with chat-front.ts' if on else 'as Pi does it',flush=True)
        pi=subprocess.Popen([N+'/pi','--mode','rpc','--no-session','--model','local/qwen4-35b-a3b-ud-q4_k_xl',*X,*(['--extension',str(ENGINE/'7800xt/pi/chat-front.ts')] if on else [])],cwd=A,env={**os.environ,'PATH':N+':'+os.environ['PATH'],'PI_CODING_AGENT_DIR':str(A),'NOTES_FILE':str(NOTES)},stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True); threading.Thread(target=lambda:[q.put(l) for l in pi.stdout],daemon=True).start()
        for what,x in [('long chat',f'Test {on}. Answer only OK, no tools.\n'+'\n'.join(m['content'] for m in chat(KB)[::2]))]+JOBS:
            t=time.time(); r=[]; calls=[]; think=[]; txt=''; pi.stdin.write(json.dumps({"type":"prompt","message":x})+'\n'); pi.stdin.flush()
            while True:
                d=json.loads(q.get(timeout=300)); m=d.get('message') or {}
                if d.get('type')=='message_end' and m.get('role')=='assistant': r.append((m['usage']['input'],m['usage']['cacheRead'])); calls+=[y['name']+(' '+json.dumps(y['arguments']))[:60] for y in m['content'] if y.get('type')=='toolCall']; think+=[y['thinking'] for y in m['content'] if y.get('type')=='thinking']; txt=' '.join(y.get('text','') for y in m['content'] if y.get('type')=='text')
                if d.get('type')=='agent_settled' or d.get('type')=='response' and d.get('success') is False: break
            print(f'  {what:22s} {time.time()-t:6.2f} s   read/remembered per answer: {r}   {txt.strip()[:70]!r}   calls: {calls[:6]}',flush=True)
            if os.environ.get('THINK'): print('     ','\n      '.join(x.strip()[:700].replace('\n',' ') for x in think[:4]),flush=True)
        pi.terminate(); pi.wait(); print('  saved:',NOTES.read_text().split('\n')[:-1])
finally:
    if p: stop(p)
    shutil.rmtree(S,ignore_errors=True); shutil.rmtree(A,ignore_errors=True)
