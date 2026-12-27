"""An answer that ends in the middle of its thinking leaves the user with nothing.  Provokes that (a bias on the end token) with and without the server's think_eos_ban.

    python3 think_end.py NAME[:ENV=V,--flag=V,N=10,BIAS=9]
"""
import sys
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); N=int(e.pop('N','10')); BIAS=float(e.pop('BIAS','9'))
Q=["Is 7919 prime? Check it by hand.","Write a Python function that reverses the words of a sentence.","How many ways are there to climb 10 stairs with steps of 1 or 2?","Explain why the sky is blue in three sentences.","Sort 9 4 7 1 8 by hand with insertion sort."]
for on in ('false','true'):
    p,_=start(config({**e,'cfg.think_eos_ban':on}),f'{name}.{on}',1); empty=0; t0=time.time(); w=0
    try:
        for i in range(N):
            b={"model":"m","stream":False,"max_tokens":4000,"temperature":1,"top_p":.95,"top_k":20,"seed":i,"reasoning_effort":"high","logit_bias":{"248046":BIAS},"messages":[{"role":"user","content":Q[i%len(Q)]}]}
            r=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300)); m=r['choices'][0]
            w+=r['usage']['completion_tokens']; empty+=not (m['message'].get('content') or '').strip()
    finally: stop(p)
    k=(D/f'{name}.{on}.1.server.log').read_text().count('end token inside thinking'); print(f'think_eos_ban {on}: {empty} of {N} answers empty, {k} endings prevented, {w} tokens, {time.time()-t0:.0f} s',flush=True)
