"""Pi's automatic compaction at the limit (a context window of 100,000 tokens stands in for the real one), prepared ahead or not.

    python3 compact_auto.py NAME[:ENV=V,--flag=V]      ONLY=early+fast; FORM=chat (a long message crosses the limit) or tools (an agent run that reads files crosses it) or slow (no rest before that run, but a tool of 25 s in it); KB=N: size of the chat (262)
"""
import json,sys,subprocess,time,os,shutil,threading,queue,socket,glob
import restart_wait_lib as R
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KB=int(e.pop('KB','262')); ONLY=e.pop('ONLY','early+fast').split('+')
c=R.config(e); S=R.D/f'{name}.spill'; shutil.rmtree(S,ignore_errors=True); c['args']+=['--conversation-spill-dir',str(S)]
NODE=sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/v*/bin')))[-1]; A=R.D/f'{name}.pi'; shutil.rmtree(A,ignore_errors=True); A.mkdir()
(A/'models.json').write_text(json.dumps({"providers":{"local":{"baseUrl":f"http://127.0.0.1:{R.PORT}/v1","api":"openai-completions","apiKey":"none","models":[{"id":c['model_name'],"name":"lab","reasoning":True,"input":["text"],"contextWindow":100000,"maxTokens":8192}]}}}))
(A/'settings.json').write_text(json.dumps({"defaultThinkingLevel":"high","compaction":{"enabled":True}}))
FACTS=["The release must stay compatible with Python 3.9.","The deploy key folder is /srv/kiwi-7391.","We decided to keep the retry limit at 17 because the gateway drops slower clients.","The bug to fix next is in parse_ranges(), it loses the last range."]
class Pi:
    def __init__(s,ext):
        s.p=subprocess.Popen([NODE+'/pi','--mode','rpc','--no-session','--model','local/'+c['model_name']]+([y for x in ('chat-front.ts','fast-compaction.ts') for y in ('--extension',str(R.ENGINE/'7800xt/pi'/x))] if ext else []),cwd=A,env={**os.environ,'PATH':NODE+':'+os.environ['PATH'],'PI_CODING_AGENT_DIR':str(A),'FAST_COMPACTION_DEBUG':'1','FAST_COMPACTION_EARLY':'0' if ext!='early' else '24000','PI_OFFLINE':'1'},stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(R.D/f'{name}.pi.log','a'),text=True); s.q=queue.Queue()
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
FORM=os.environ.get('FORM','chat'); H=R.chat(KB+160)[::2]; k=max(1,len(H)*KB//(KB+160)//4); extra='\n'.join(m['content'] for m in H[4*k:]); p=None
for i in range(6): (A/f'part{i}.txt').write_text(extra[i*12000:(i+1)*12000])
try:
    p,t=R.start(c,name,1)
    for kind in ONLY:
        pi=Pi('early' if kind=='early' else True); log=[]
        def until(d):
            y=d.get('type')
            if y=='message_end' and d['message'].get('role')=='assistant': log.append((time.time(),'tokens',{'reason':str(d['message']['usage'].get('totalTokens'))}))
            if y in ('compaction_start','compaction_end','tool_execution_start') or (y=='message_update' and (not log or log[-1][1]!=y)): log.append((time.time(),y,d))
            return y=='agent_settled'
        for i in range(4): pi.do({"type":"prompt","message":(f"Test {kind}. " if i==0 else "")+FACTS[i]+"\nDo not use tools. Read this and answer only OK.\n"+'\n'.join(m['content'] for m in H[i*k:(i+1)*k])},until)
        print(kind,'compactions before the rest:',sum(x[1]=='compaction_end' for x in log)); time.sleep(20 if FORM!='slow' else 0)
        log.clear(); a=time.time()
        pi.do({"type":"prompt","message":"The release is called Walnut. "+("Read this and answer only OK. No tools.\n"+extra[:70000] if FORM=='chat' else "Read part0.txt, part1.txt, part2.txt, part3.txt, part4.txt and part5.txt, one read call at a time, in this order. "+("After part0.txt run the bash command `sleep 19` before you go on. " if FORM=='slow' else "")+"Then answer only OK.")},until)
        for x in log: print(f"   {x[0]-a:6.1f} s  {x[1]}",(x[2].get('reason') or '')+' '+str((x[2].get('result') or {}).get('tokensBefore','')) if x[1][0] in 'ct' and x[1]!='tool_execution_start' else '')
        su=[x[2]['result']['summary'] for x in log if x[1]=='compaction_end' and x[2].get('result')]; print('   in the summary:',[w for w in ('3.9','kiwi-7391','17','parse_ranges','Walnut') if su and w in su[-1]],len(su[-1]) if su else None,flush=True); n=len(list(R.D.glob('ca.summary.*'))); (R.D/f'ca.summary.{n}.{kind}.md').write_text(su[-1] if su else '')
        q=pi.do({"type":"prompt","message":"Do not use tools. From our conversation: the Python version, the deploy key folder, the retry limit, the function with the bug and the name of the release?"},until)
        print(f"   next answer starts after {q[1]:.1f} s; facts {sum(w in q[2] for w in ('3.9','kiwi-7391','17','parse_ranges','Walnut'))}/5 {'' if 'Walnut' in q[2] and '7391' in q[2] else q[2][:500]!r}",flush=True); pi.p.kill()
finally:
    if p: R.stop(p)
    shutil.rmtree(S,ignore_errors=True); shutil.rmtree(A,ignore_errors=True)
