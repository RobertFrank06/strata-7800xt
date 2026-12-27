"""Speed as an agent feels it: many short turns in one chat, each a tool result to read and a short answer to write.

    python3 speed_turns.py NAME[:ENV=V,--flag=V] ...      one engine start per NAME; REPS=N chats per start (1); START=KB of code in the chat before the first turn (40)
Prints per size of the tool result: reading, writing, the rest (request to answer minus both); and the sum over the chat, which is the number to compare.
"""
import sys,os,re,time,json,statistics as st
args=sys.argv[1:]; sys.argv=sys.argv[:1]
import speed_agent as A, speed_long as L, restart_wait_lib as R
SIZES=[600,6000,1500,300,12000,2500,900,4000,300,8000,1500,600,3000,25000,900,2000]   # characters of each tool result, about 3.3 a token
ASK=["What does this part do? Two sentences.","Which bug could hide in here? Name one and show the fixed lines.","Write a pytest test for one function in here.","Read the next part.","Name the riskiest line and say why."]
PAT=re.compile(r'strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms.*?, (\d+) generated in (\d+) ms')
TEXT=''.join(f.read_text(errors='ignore').replace('<|','< ') for f in L.FILES[20:])
same=[]   # the first arm's answers go into every arm's chat: one different word would lead to another chat and another sum
for arm in args:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); A.TEMP=float(e.pop('TEMP','0')); A.HIST=[]
    c=R.config(dict(e)); S=R.D/f'{name}.spill'; c['args']+=['--conversation-spill-dir',str(S)]; p,_=R.start(c,name,1); rows=[]; texts=[]
    try:
        A.ask(A.S['write'][0][0],0,1,200)
        for rep in range(int(os.environ.get('REPS','1'))):
            m=[A.U(f'Chat {rep}.')]+L.history(int(os.environ.get('START','40'))); A.ask(m+[A.U('Say ok.')],0,1,4); at=rep*70000
            for i,n in enumerate(SIZES):
                m+=[A.U(ASK[i%5]),A.call(500+i,'read',{'path':f'part{i}.py'}),A.res(500+i,TEXT[at:at+n])]; at+=n; pos=os.path.getsize(c['log']); t=time.time(); r=A.ask(m,0,7,150); t=time.time()-t; a=r['choices'][0]['message']; texts.append(a); same.append(a) if len(same)<=len(rows) else None; m.append(same[len(rows)])
                x=None
                for _ in range(20):
                    x=PAT.search(open(c['log'],errors='ignore').read()[pos:])
                    if x: break
                    time.sleep(.01)
                x=list(map(int,x.groups())); rows.append((n,x[2],x[3],x[4],x[5],1000*t-x[3]-x[5],x[0]))
        print(name)
        for lo,hi in ((0,1000),(1000,3500),(3500,9000),(9000,99999)):
            q=[r for r in rows if lo<=r[0]<hi]; f=lambda i:st.mean(r[i] for r in q)
            print(f'  {f(1):6.0f} new tokens: read {f(2):5.0f} ms, write {f(3):4.0f} tokens in {f(4):4.0f} ms ({1000*f(3)/f(4):3.0f} tok/s), rest {f(5):4.0f} ms')
        R3,W,O=[sum(r[i] for r in rows)/1000 for i in (2,4,5)]; print(f'  chat of {rows[-1][6]} tokens, {len(rows)} turns: {R3+W+O:.2f} s = read {R3:.2f} + write {W:.2f} ({sum(r[3] for r in rows)/W:.0f} tok/s) + rest {O:.2f}',flush=True)
        (R.D/f'{name}.turns.json').write_text(json.dumps([rows,texts]))
    finally:
        R.stop(p); __import__('shutil').rmtree(S,ignore_errors=True)
