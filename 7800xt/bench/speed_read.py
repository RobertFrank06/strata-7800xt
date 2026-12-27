"""Time to read tool results of fixed sizes into a running chat (the same text for every arm).

    python3 speed_read.py NAME[:ENV=V,--flag=V] ...      ROUNDS=N readings per size (6); SIZES=characters,...; START=KB of code in the chat first (30)
Milliseconds per size are medians; "a turn" weighs the sizes as agent work does (many small ones).
"""
import sys,os,re,time,json,statistics as st
args=sys.argv[1:]; sys.argv=sys.argv[:1]
import speed_agent as A, speed_long as L, restart_wait_lib as R
SIZES=list(map(int,os.environ.get('SIZES','400,1600,3300,6600,13000').split(','))); W=[4,4,3,2,1]
PAT=re.compile(r'strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms')
TEXT=''.join(f.read_text(errors='ignore').replace('<|','< ') for f in L.FILES[20:])
for arm in args:
    name,env=(arm.split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); A.TEMP=0; A.HIST=[]
    c=R.config(dict(e)); S=R.D/f'{name}.spill'; c['args']+=['--conversation-spill-dir',str(S)]; p,_=R.start(c,name,1); D={n:[] for n in SIZES}; ans=[]
    try:
        A.ask(A.S['write'][0][0],0,1,200); m=[A.U('Hello.')]+L.history(int(os.environ.get('START','30'))); A.ask(m+[A.U('Say ok.')],0,1,4); at=0; i=0
        for r in range(int(os.environ.get('ROUNDS','6'))):
            for n in SIZES:
                i+=1; m+=[A.U('Read the next part and say what it does.'),A.call(500+i,'read',{'path':f'part{i}.py'}),A.res(500+i,TEXT[at:at+n])]; at+=n; pos=os.path.getsize(c['log']); a=A.ask(m,0,7,24); x=None
                m.append({'role':'assistant','content':f'Part {i} is clear.'}); ans.append(a['choices'][0]['message'])
                while not x: x=PAT.search(open(c['log'],errors='ignore').read()[pos:]); time.sleep(.005)
                D[n].append((int(x[3]),int(x[4])))
        med=[st.median(v[1] for v in D[n]) for n in SIZES]; w=(W+[1]*9)[:len(SIZES)]
        print(f'{name:10s} '+'  '.join(f'{st.median(v[0] for v in D[n]):.0f} tok {t:.0f} ms' for n,t in zip(SIZES,med))+f'  | a turn {sum(a*b for a,b in zip(w,med))/sum(w):.0f} ms',flush=True)
        (R.D/f'{name}.read.json').write_text(json.dumps([D,ans]))
    finally:
        R.stop(p); __import__('shutil').rmtree(S,ignore_errors=True)
