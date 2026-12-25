# mix.py DIR NAME...: tok/s of speed_agent.py runs at a fixed mix of work, so that a longer edit does not count as a faster engine
import json,glob,sys,statistics as st
W={'edit':550,'write':800,'debug':28,'summary':400}   # usual tokens per kind
for n in sys.argv[2:]:
    R=[json.load(open(f)) for f in sorted(glob.glob(f'{sys.argv[1]}/{n}.*.result.json'))]
    if not R: continue
    v=[sum(W.values())/sum(w/r[k]['tps'] for k,w in W.items()) for r in R]
    print(f"{n:6s} {len(v):2d} runs  {st.mean(v):6.1f} +- {st.stdev(v)/len(v)**.5 if len(v)>1 else 0:4.1f}  ({min(v):.0f}-{max(v):.0f})  "+' '.join(f"{k} {st.mean(r[k]['tps'] for r in R):.0f}" for k in W))
