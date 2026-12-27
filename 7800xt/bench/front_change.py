"""What a changing list of MCP servers in Pi's instructions costs: a chat, an engine restart, the chat opened again, and two messages in it.

    python3 front_change.py NAME[:ENV=V,--flag=V] ...      KB=N: size of the chat (default 400); FRONT=pi (as Pi does it) or steady (pi/chat-front.ts)
"""
import sys,shutil
import restart_wait_lib as L
from restart_wait_lib import *
N=['blender','blockbench','context7','godot','playwright','rea']; S0=L.SYS
B=lambda f:S0+'\n\n<codemode>\nNamespaces of tools scripts can call:\n'+'\n'.join(f'- mcp__{n}'+f(n) for n in N)+'\n</codemode>'
DONE=B(lambda n:f': tools for {n}'); WAIT=B(lambda n:' (connecting: its tools are not listed yet; a call to one by name waits for it)')
for arm in sys.argv[1:]:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KB=int(e.pop('KB','400')); pi=e.pop('FRONT','pi')=='pi'
    c=config(e); S=D/f'{name}.spill'; shutil.rmtree(S,ignore_errors=True); c['args']+=['--conversation-spill-dir',str(S)]; p=None
    def say(what,H,q,connecting):
        L.SYS=WAIT if connecting and pi else DONE; H=H+[{"role":"user","content":q}]; r=ask(H); show(what,r); return H+[{"role":"assistant","content":r[3]}]
    try:
        p,t=start(c,name,1); print(name); H=say('new chat, 1st message',[],'Say hello.',True); H=say('new chat, 2nd message',H,'Say goodbye.',False)
        H=say('long chat, first read',H+chat(KB),'What is the storage code for this project?',False); stop(p)
        p,t=start(c,name,2); H=say('opened again, 1st message',H,'What was that code again?',True); H=say('opened again, 2nd message',H,'And which file did I show you first?',False); say('opened again, 3rd message',H,'Which one was the second?',False)
    finally:
        if p: stop(p)
        shutil.rmtree(S,ignore_errors=True)
