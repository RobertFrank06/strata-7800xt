"""Does the engine ever write a word that the sampling settings rule out?

    python3 impossible_words.py NAME[:ENV=V,--flag=V,TOK=8000,N=8]      long thoughts with temperature 1, top_p 0.95, top_k 20
The words are recorded (STRATA_DUMP_TOKENS_DIR), played back in a second start (STRATA_FOLLOW_DIR) and scored.  With top_p 0.95 a word is ruled out when the
model gives another one more than 95%.  Playing back differs a little from writing, so only more than 98% counts; those are listed.
"""
import sys,shutil,math
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); TOK=int(e.pop('TOK','8000')); K=int(e.pop('N','8'))
Q=["Write patch.py with a function apply(text, diff) that applies a unified diff with any number of hunks, with fuzzy positions and 'No newline at end of file'. Think it through completely, with all special cases.",
"Write a cron expression parser with next_run(expr, after). Think through every special case before you answer.","Design a regular expression engine in Python with groups, classes, lazy and greedy repeats and backreferences. Think it through in detail.",
"Prove that there are infinitely many primes of the form 4k+3, then try 4k+1, and check each step.","Write an arithmetic expression evaluator with the precedence of Python, including unary minus and **. Think about all wrong inputs.",
"Plan a B-tree in Python with insert, delete and range search; write out the code while you think, and test it by hand on an example.","A 5x5 grid has a knight in a corner. Is there a tour that visits all squares? Find one by hand and check it.",
"Write a text justifier for paragraphs with long words, and check it by hand with six examples while thinking."][:K]
O=D/f'{name}.tok'; shutil.rmtree(O,ignore_errors=True); O.mkdir(); LP=D/f'{name}.lp.txt'; LP.unlink(missing_ok=True)
def ask(q,i):
    b={"model":"m","stream":False,"max_tokens":TOK,"temperature":1,"top_p":.95,"top_k":20,"seed":100+i,"reasoning_effort":"xhigh","messages":[{"role":"user","content":q}]}
    r=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600))
    m=r['choices'][0]; return r['usage']['completion_tokens'],m['finish_reason'],len(m['message'].get('content') or '')
for step,x in (('write',{'STRATA_DUMP_TOKENS_DIR':str(O)}),('play back',{'STRATA_FOLLOW_DIR':str(O),'STRATA_FOLLOW_LOGPOS':str(LP)})):
    p,_=start(config({**e,**x}),name+'.'+step.split()[0],1)
    try: r=[ask(q,i) for i,q in enumerate(Q)]
    finally: stop(p)
    print(step,'(words, end, characters of the answer):',r,flush=True)
n=0; bad=[]; rare=0
for l in open(LP):
    a=l.split('\t') if '\t' in l else l.replace(',',' ').split()
    try: pos,tok,lp,best,lb=int(a[0]),int(a[1]),float(a[2]),int(a[3]),float(a[4])
    except (ValueError,IndexError): continue
    n+=1; rare+=lp<math.log(.001)
    if tok!=best and lb>math.log(.98): bad.append((pos,tok,round(math.exp(lp),6),best,round(math.exp(lb),4)))
print(f'{n} words scored, {len(bad)} ruled out by the settings, {rare} below 0.1%')
for b in bad[:30]: print('  position %d: wrote %d (%.6f), best %d (%.4f)'%b)
