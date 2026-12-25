# filecheck.py NAME...: lines changed by speed_rewrite.py's three big replies that nobody asked for
import json,sys,difflib,os,pathlib
L=pathlib.Path(os.__file__).parent
for g in sys.argv[1:]:
    v=json.load(open(f'out/{g}.result.json'))['big']['text']; out=[]
    for n,ok,m in zip(('colorsys.py','bisect.py','sched.py'),('hls_to_rgb_color','import logging','def cancel('),v):
        try: t=json.loads(m['tool_calls'][0]['function']['arguments'])['content']
        except Exception: out.append((n,'no file')); continue
        d=[x for x in difflib.unified_diff((L/n).read_text().rstrip().splitlines(),t.rstrip().splitlines(),n=0,lineterm='') if x[0]=='+' and x[:3]!='+++' and ok not in x]
        if d: out.append((n,d))
    print(g,out or 'clean',flush=True)
