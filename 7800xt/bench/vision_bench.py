"""The picture reader alone: start, time per picture, video memory, and how close it is to the CPU reader.

    python3 vision_bench.py PICTURE MAX_TOKENS ARM...     ARM = cpu | gpu[:ENV=V,ENV=V]   (the first arm is the reference for the likeness)
"""
import sys,os,time,json,subprocess,glob,pathlib,array,math
R=pathlib.Path(__file__).resolve().parents[2]; O=R/'7800xt/bench/out'; pic=os.path.abspath(sys.argv[1]); mt=sys.argv[2]
v=json.load(open(R/'terminal/strata-qwen4-35b-a3b-ud-q4_k_xl.json'))['vision']
card=max(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'),key=lambda f:int(open(f.replace('used','total')).read())); used=lambda:int(open(card).read())>>20
def floats(f):
    b=open(f,'rb').read(); a=array.array('f'); a.frombytes(b[len(b)%4:]); return a
ref=None
for arm in sys.argv[3:]:
    kind,env=(arm.split(':',1)+[''])[:2]; gpu=kind=='gpu'; base=used(); out=O/'vision.sve'; t=time.time()
    p=subprocess.Popen([str(R/'build-vision/bin/strata-vision-hip') if gpu else v['exe'],'--mmproj',v['mmproj'],'--model','x','--max-tokens',mt,'--threads','10']+(['--gpu'] if gpu else []),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(O/'vision.log','w'),text=True,env={**os.environ,**dict(x.split('=',1) for x in env.split(',') if x)})
    r=p.stdout.readline(); s=time.time()-t
    if not r.startswith('READY'): print(arm,'did not start:',open(O/'vision.log').read()[-500:]); continue
    ms=[]; peak=used()
    for i in range(6 if gpu else 1):
        p.stdin.write(f'ENC {pic} {out}\n'); p.stdin.flush(); r=p.stdout.readline().split()
        if r[:1]!=['OK']: print(arm,'failed',r,open(O/'vision.log').read()[-300:]); break
        ms.append(float(r[4])); peak=max(peak,used())
    else:
        a=floats(out); n=int(r[1]); a=a[-(n*(len(a)//n)):]; ref=ref or a; k=min(len(a),len(ref)); a2=a[-k:]; r2=ref[-k:]
        cos=sum(x*y for x,y in zip(a2,r2))/math.sqrt(sum(x*x for x in a2)*sum(y*y for y in r2))
        print(f'{arm}: start {s:.2f} s, {r[1]} tokens, first {ms[0]:.0f} ms, then {sorted(ms[1:] or ms)[len(ms[1:])//2]:.0f} ms, {peak-base} MiB on the card, likeness {cos:.6f}',flush=True)
    p.stdin.close(); p.wait(20)
