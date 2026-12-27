"""Real Pi runs a command that never ends: does ../pi/command-limit.ts get it going again?

    python3 hung_command.py NAME[:ENV=V,--flag=V]      with a limit of 10 seconds instead of 300
"""
import sys,shutil,glob
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); N=sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/v*/bin')))[-1]
W=D/f'{name}.w'; shutil.rmtree(W,ignore_errors=True); (W/'agent').mkdir(parents=True); (W/'count.py').write_text("def countdown(n):\n    while n != 0:\n        n -= 2\n    return 'done'\nprint(countdown(7))\n")
(W/'agent/models.json').write_text(json.dumps({"providers":{"local":{"baseUrl":f"http://127.0.0.1:{PORT}/v1","api":"openai-completions","apiKey":"none","models":[{"id":'qwen4-35b-a3b-ud-q4_k_xl',"name":"lab","reasoning":True,"input":["text"],"contextWindow":262144,"maxTokens":16000}]}}}))
p,_=start(config(e),name,1)
try:
    for limit in ('0','10'):
        t=time.time(); cmd=['bwrap','--ro-bind','/','/','--dev','/dev','--proc','/proc','--unshare-pid','--tmpfs','/tmp','--bind',str(W),str(W),'--die-with-parent',N+'/pi','--mode','json','--no-session','--model','local/qwen4-35b-a3b-ud-q4_k_xl','--extension',str(ENGINE/'7800xt/pi/command-limit.ts'),'-p','Run python3 count.py right away with the bash tool, without reading it first and without a time limit of your own. Then tell me what it printed; if it does not work, find out why.']
        try: r=subprocess.run(cmd,cwd=W,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=60,env={**os.environ,'PATH':N+':'+os.environ['PATH'],'PI_CODING_AGENT_DIR':str(W/'agent'),'PI_OFFLINE':'1','COMMAND_LIMIT':limit}).stdout
        except subprocess.TimeoutExpired: print(f'limit {limit}: still waiting after 60 s'); continue
        M=[json.loads(l)['message'] for l in r.split('\n') if '"message_end"' in l]; print(f'limit {limit}: finished after {time.time()-t:.0f} s;',[y['arguments'] for m in M if m['role']=='assistant' for y in m['content'] if y['type']=='toolCall'][:3],'->',''.join(y.get('text','') for y in M[-1]['content'])[:300].replace(chr(10),' '))
finally: stop(p); shutil.rmtree(W,ignore_errors=True)
