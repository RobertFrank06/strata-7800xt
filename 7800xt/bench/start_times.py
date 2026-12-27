"""When each line of the engine's log appears during a start, and when it is ready.

    python3 start_times.py NAME[:ENV=V,...] ...      PICS=card: the picture reader on the card; GAP=ms: only lines that come this long after the one before (60)
"""
import sys,os,time,threading,pathlib
import restart_wait_lib as R
GAP=int(os.environ.get('GAP','60'))
for arm in sys.argv[1:]:
    name,env=(arm.split(':',1)+[''])[:2]; c=R.config(dict(x.split('=',1) for x in env.split(',') if x)); rows=[]; stop=[0]
    if os.environ.get('PICS')=='card': v=c['vision']; v.update(cpu_exe=v['exe'],exe=str(R.ENGINE/'build-vision/bin/strata-vision-hip'),gpu=True,elastic=True,elastic_mib=470,elastic_idle_s=120,max_tokens=2040)
    t0=time.time()
    d=R.D
    for f in d.glob(f'{name}.*engine.log'): f.unlink()
    def watch():
        f=None; buf=''
        while not stop[0]:
            if f is None:
                g=[x for x in d.glob(f'{name}.*engine.log')]; f=open(g[0],errors='ignore') if g else None
            if f:
                buf+=f.read()
                while '\n' in buf: l,buf=buf.split('\n',1); rows.append((time.time()-t0,l))
            time.sleep(.004)
    th=threading.Thread(target=watch); th.start(); p=None
    try: p,t=R.start(c,name,1); time.sleep(.3)
    finally:
        stop[0]=1; th.join()
        if p: R.stop(p)
    print(f'{name}: ready after {t if isinstance(t,(int,float)) else "?"} s'); last=0
    for a,l in rows:
        if 1000*(a-last)>=GAP: print(f'  {a:6.2f}  +{1000*(a-last):5.0f} ms  {l[:130]}')
        last=a
