"""copy_many.py N NAME[:ENV=V,...] ...: N rewrites of colorsys.py's first part per engine start (new seeds, a small other request in between);
counts copies with a changed line nobody asked for."""
import sys,pathlib,re
N=int(sys.argv[1]); src=pathlib.Path(__file__).with_name('speed_rewrite.py').read_text()
head,tail=src.split("for arm in sys.argv[1:]:\n",1)
a,b=tail.split("        ask(S['small'][0][0],0,1,200)",1); fin="    finally:\n"+b.split("    finally:\n",1)[1]
mid='''        good=[l.rstrip() for l in (LIB/'colorsys.py').read_text().splitlines()]; ok=set(good)|{l.replace('hls_to_rgb','hls_to_rgb_color') for l in good}; bad=[]; seen=0
        for i in range(N):
            globals()['SYS']=f'Session {i+SEED+1}. '+SYS0   # another first line: the prompt is read again, not taken from the cache
            ask(S['small'][i%2][0],0,1000+i,150)
            m=ask(S['big'][0][0],0,2000+i+SEED,LEN)['choices'][0]['message']
            if i==0: (D/f'{name}.first.json').write_text(json.dumps(m))
            raw=(m.get('tool_calls') or [{'function':{'arguments':m.get('content') or ''}}])[0]['function']['arguments']
            try: t=json.loads(raw)['content']
            except Exception: t=raw.encode().decode('unicode_escape',errors='ignore') if '\\\\n' in raw else raw
            ls=[l.rstrip() for l in t.split('\\n')]; seen+=any('# g = ' in l for l in ls)
            d=[l for l in ls if l.strip() and l not in ok and 'content' not in l]
            if d and 'oldText' not in raw: bad.append((i,d[:3]))
        print(f'{name}: {len(bad)} of {N} copies changed; reached the comment {seen}',bad[:4],flush=True)
'''
a=a.replace("LEN=int(e.pop('LEN','2500'));","LEN=int(e.pop('LEN','2500')); SEED=int(e.pop('SEED','0'));")
exec(compile(head+"SYS0=SYS\nfor arm in sys.argv[2:]:\n"+a+mid+fin,'many','exec'))
