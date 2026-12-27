"""Cases for ../pi/chat-front.ts and fast-compaction.ts in real Pi, with a stand-in for the engine (no GPU, seconds).

    python3 front_cases.py [FOLDER_WITH_THE_EXTENSIONS]

1. a "!" command before the first message: does the first line of the prompt get the level that is set?
2. low, then high, then a compaction: is the chat that is read ahead the start of the next request (messages, tools, level)?
"""
import sys,json,os,glob,shutil,subprocess,tempfile,threading,queue,time,http.server,pathlib
X=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else pathlib.Path(__file__).parents[1]/'pi').resolve(); LOG=[]
class H(http.server.BaseHTTPRequestHandler):
    def log_message(s,*a): pass
    def do_POST(s):
        b=json.loads(s.rfile.read(int(s.headers['Content-Length']))); LOG.append(b); s.send_response(200)
        u={"prompt_tokens":3000,"completion_tokens":5,"total_tokens":3005}
        if not b.get('stream'):
            s.send_header('Content-Type','application/json'); s.end_headers(); s.wfile.write(json.dumps({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"## Goal\nx\n## Next Steps\n1. y"}}],"usage":u}).encode()); return
        s.send_header('Content-Type','text/event-stream'); s.end_headers()
        for d in ({"choices":[{"index":0,"delta":{"role":"assistant","content":"OK "+"word "*300}}]},{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":u}): s.wfile.write(('data: '+json.dumps(d)+'\n\n').encode())
        s.wfile.write(b'data: [DONE]\n\n')
srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),H); threading.Thread(target=srv.serve_forever,daemon=True).start()
N=sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/v*/bin')))[-1]; bad=0
def run(level,steps):
    A=pathlib.Path(tempfile.mkdtemp(prefix='front-cases-')); LOG.clear()
    (A/'models.json').write_text(json.dumps({"providers":{"local":{"baseUrl":f"http://127.0.0.1:{srv.server_port}/v1","api":"openai-completions","apiKey":"none","models":[{"id":"qwen4-test","name":"t","reasoning":True,"input":["text"],"contextWindow":262144,"maxTokens":4096,"compat":{"supportsReasoningEffort":True}}]}}}))
    (A/'settings.json').write_text(json.dumps({"defaultThinkingLevel":level,"compaction":{"enabled":True,"keepRecentTokens":500}}))
    p=subprocess.Popen([N+'/pi','--mode','rpc','--no-session','--model','local/qwen4-test','--extension',str(X/'chat-front.ts'),'--extension',str(X/'fast-compaction.ts')],cwd=A,env={**os.environ,'PATH':N+':'+os.environ['PATH'],'PI_CODING_AGENT_DIR':str(A),'FAST_COMPACTION_DEBUG':'1'},stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(A/'err','w'),text=True)
    q=queue.Queue(); threading.Thread(target=lambda:[q.put(json.loads(l)) for l in p.stdout if l[0]=='{'],daemon=True).start()
    try:
        for d in steps:
            p.stdin.write(json.dumps(d)+'\n'); p.stdin.flush(); end='agent_settled' if d['type']=='prompt' else 'response'
            while True:
                r=q.get(timeout=30)
                if r.get('success') is False: sys.exit(f'pi: {r}')
                if r.get('type')==end: break
            if d['type']=='compact': time.sleep(1.5)
        return list(LOG),(A/'err').read_text()
    finally: p.terminate(); p.wait(); shutil.rmtree(A,ignore_errors=True)
level=lambda s:{"type":"set_thinking_level","level":s}; say=lambda s:{"type":"prompt","message":s}
front=lambda b:(b.get('chat_template_kwargs') or {}).get('front_effort')
def check(what,ok,more=''):
    global bad; bad+=not ok; print(('right  ' if ok else 'WRONG  ')+what,more)
L,err=run('low',[{"type":"bash","command":"echo hi"},say('one'),level('high'),say('two')])
check('"!" command first, level low',front(L[0]) in (None,'low'),f"front {front(L[0])}, asked {L[0].get('reasoning_effort')}")
check('   the front stays after a change to high',front(L[1]) in (None,front(L[0])) and L[1]['messages'][:len(L[0]['messages'])]==L[0]['messages'],f"front {front(L[1])}, asked {L[1].get('reasoning_effort')}")
L,err=run('low',[say('one'),level('high'),*[say(f'question {i} '+'text '*200) for i in range(5)],{"type":"compact"},say('after')])
a=[b for b in L if b.get('max_tokens')==1]
if not a: check('a chat is read ahead after the compaction',False,err[-300:])
else:
    a,b=a[-1],L[-1]; same=b['messages'][:len(a['messages'])]==a['messages']
    check('what is read ahead starts the next request',same and front(a)==front(b) and a.get('tools')==b.get('tools'),f"messages {same}, tools {a.get('tools')==b.get('tools')} ({len(b.get('tools') or [])}), front {front(a)} / {front(b)}")
sys.exit(bad>0)
