"""Pictures through the whole engine with the reader on the card: time, video memory, small text, and the chat's speed beside it.

    python3 vision_chat.py "ENV=V,--flag=V" MAX_TOKENS,MAX_TOKENS LINES.txt PICTURE...      asks for lines 12 and 28 of LINES.txt; MAX_TOKENS 300c: the CPU reader
"""
import sys,time,json,base64,urllib.request,os,glob,shutil
import restart_wait_lib as R
F=dict(x.split('=',1) for x in sys.argv[1].split(',') if x); T=open(sys.argv[3]).read().split('\n'); want=[T[i].split('  ',1)[1].strip().split('(')[0] for i in (11,27)]
card=max(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'),key=lambda f:int(open(f.replace('used','total')).read())); tot=int(open(card.replace('used','total')).read())>>20; free=lambda:tot-(int(open(card).read())>>20)
def ask(content,n=120):
    q=urllib.request.Request(f'http://127.0.0.1:{R.PORT}/v1/chat/completions',json.dumps({"model":"strata","max_tokens":n,"temperature":0,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":False},"messages":[{"role":"user","content":content}]}).encode(),{"Content-Type":"application/json"}); a=time.time(); d=json.load(urllib.request.urlopen(q,timeout=120)); return time.time()-a,d['usage'],d['choices'][0]['message']['content']
CODE="Write a Python class for a bank account with deposit, withdraw, transfer, history and tests. Only code."
for mt in sys.argv[2].split(','):
    c=R.config(dict(F)); v=c['vision']; cpu=mt.endswith('c'); v['max_tokens']=int(mt.rstrip('c'))
    if not cpu: v.update(cpu_exe=v['exe'],exe=str(R.ENGINE/'build-vision/bin/strata-vision-hip'),gpu=True,elastic=True,elastic_mib=470,elastic_idle_s=float(os.environ.get('IDLE','120')))
    S=R.D/'vc.spill'; c['args']+=['--conversation-spill-dir',str(S)]; p,t=R.start(c,'vc',1); print(f'max tokens {mt}: ready {t:.1f} s, {free()} MiB free',flush=True)
    try:
        ask("hi",5); t,u,_=ask(CODE,500); print(f'  chat before: {u["completion_tokens"]/t:.0f} tok/s')
        for f in sys.argv[4:]:
            for k in range(2):
                b=base64.b64encode(open(f,'rb').read()+bytes([k])).decode(); t,u,x=ask([{"type":"image_url","image_url":{"url":"data:image/png;base64,"+b}},{"type":"text","text":"Copy line 12 and line 28 of this code exactly, nothing else."}])
                print(f'  {os.path.basename(f)}: {t:.2f} s, {u["prompt_tokens"]} tokens, {sum(w in x for w in want)}/2 lines right, {free()} MiB free',flush=True)
        t,u,_=ask(CODE+" ",500); print(f'  chat after: {u["completion_tokens"]/t:.0f} tok/s')
        if 'IDLE' in os.environ: time.sleep(float(os.environ['IDLE'])+12); print(f'  idle: {free()} MiB free')
    finally: R.stop(p); shutil.rmtree(S,ignore_errors=True)
