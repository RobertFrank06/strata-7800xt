"""Does the instruction that asks for a summary end up in the summary, as if the user had said it?

    python3 compact_leak.py http://127.0.0.1:8098/v1 N ../pi/fast-compaction.ts [OTHER.ts ...]
    SESSIONS=a.jsonl:b.jsonl PLACES=5 python3 compact_leak.py ...      the same in recorded Pi chats, cut off right after a tool's result
Three short made-up chats, N summaries each with the PROMPT of every file.  Prints the lines that repeat the instruction.
"""
import json,os,re,sys,urllib.request
URL,N,FILES=sys.argv[1],int(sys.argv[2]),sys.argv[3:]
TOOLS=[{"type":"function","function":{"name":n,"description":d,"parameters":{"type":"object","properties":{p:{"type":"string"}},"required":[p]}}} for n,d,p in (("read","Read a file","path"),("bash","Run a command","command"))]
def tool(i,n,a,out): return [{"role":"assistant","content":None,"tool_calls":[{"id":f"c{i}","type":"function","function":{"name":n,"arguments":json.dumps(a)}}]},{"role":"tool","tool_call_id":f"c{i}","content":out}]
SYS={"role":"system","content":"You are a coding agent. Use the tools to help the user."}
CHATS=[
 [SYS,{"role":"user","content":"Read a.txt and b.txt completely and tell me the number in each."},*tool(1,"read",{"path":"a.txt"},"cloud river\n"*300+"The number is 1945."),*tool(2,"read",{"path":"b.txt"},"anchor copper\n"*300+"The number is 5969."),{"role":"assistant","content":"a.txt: 1945, b.txt: 5969."}],
 [SYS,{"role":"user","content":"The tests in tests/test_date.py fail. Fix the parser, but do not touch the tests. No new packages please."},*tool(1,"bash",{"command":"pytest -q"},"FAILED tests/test_date.py::test_leap - ValueError: day is out of range\n1 failed, 14 passed"),*tool(2,"read",{"path":"src/date.py"},"def parse(s):\n    y, m, d = map(int, s.split('-'))\n    if d > 28 and m == 2:\n        raise ValueError('day is out of range')\n    return y, m, d\n")],
 [SYS,{"role":"user","content":"Make a small web page with a clock in clock.html. Dark background."},*tool(1,"bash",{"command":"ls"},"index.html\nstyle.css"),{"role":"assistant","content":"I will write clock.html with a dark background. Should it show seconds?"},{"role":"user","content":"Yes, and use 24 hours."}],
]
tx=lambda x:x if isinstance(x,str) else "\n".join(y.get("text","") for y in x or [] if y.get("type")=="text")
def places(f,k,most=100000):
    msgs=[]; tools={}; pts=[]; n=0
    for l in open(f,errors="ignore"):
        x=json.loads(l) if l.strip() else {}; m=x.get("message")
        if x.get("type")=="compaction": break
        if x.get("type")!="message" or not m: continue
        r=m["role"]
        if r=="system": tools.update({t["name"]:t for t in m.get("toolsAdded") or []}); msgs+=[] if msgs else [{"role":"system","content":tx(m["content"])}]
        elif r=="user": msgs.append({"role":"user","content":tx(m["content"]) or "(picture)"})
        elif r=="toolResult":
            msgs.append({"role":"tool","tool_call_id":m["toolCallId"],"content":tx(m["content"]) or "(picture)"})
            if 15000<n<most: pts.append(len(msgs))
        elif r=="assistant" and m.get("stopReason")!="aborted":
            n=m["usage"].get("totalTokens",0); a={"role":"assistant","content":tx(m["content"])}
            tc=[{"id":y["id"],"type":"function","function":{"name":y["name"],"arguments":json.dumps(y["arguments"])}} for y in m["content"] if y["type"]=="toolCall"]
            if tc: a["tool_calls"]=tc
            msgs.append(a)
    ids=lambda q:{c["id"] for m in msgs[:q] for c in m.get("tool_calls",[])}-{m.get("tool_call_id") for m in msgs[:q]}
    pts=[q for q in pts if not ids(q)]; T=[{"type":"function","function":{"name":t["name"],"description":t.get("description",""),"parameters":t.get("parameters") or {"type":"object","properties":{}}}} for t in tools.values()]
    return [(msgs[:pts[i*(len(pts)-1)//max(1,k-1)]],T or TOOLS) for i in range(k)] if pts else []
SESS=[f for f in os.environ.get("SESSIONS","").split(":") if f]
CHATS=[c for f in SESS for c in places(f,int(os.environ.get("PLACES","5")))] if SESS else [(c,TOOLS) for c in CHATS]
LEAK=re.compile(r"call (any )?tools|tool calls?\b.*\b(not|no|stop)|\b(no|without|not)\b[^.\n]*tool call|context[^.\n]*(full|limit)|(?<!# )checkpoint(?! summary$)|stop(ped)? working|asked (to|for)[^.\n]*summar|summary (was )?request|(?<!never )(?<!not )paus(e|ed)\b|automatic message",re.I)
def ask(chat,tools,prompt):
    body={"model":"m","messages":chat+[{"role":"user","content":prompt}],"tools":tools,"stream":False,"max_tokens":6144,"reasoning_budget_tokens":512}
    r=json.load(urllib.request.urlopen(urllib.request.Request(URL+"/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=300))["choices"][0]
    return r["finish_reason"],(r["message"].get("content") or ""),bool(r["message"].get("tool_calls"))
for f in FILES:
    p=re.search(r"const PROMPT = `(.*?)`;",open(f).read(),re.S)[1]; leaks=bad=size=0; lines=[]
    for c,T in CHATS:
        for _ in range(N):
            why,t,called=ask(c,T,p); size+=len(t)
            if why!="stop" or called or "## Goal" not in t or "## Next Steps" not in t: bad+=1; continue
            h=[l.strip() for l in t.split("\n") if LEAK.search(l)]
            leaks+=bool(h); lines+=h
    k=N*len(CHATS); print(f"{f.split('/')[-1]}: {leaks} of {k} summaries repeat the instruction, {bad} not usable, {size//k} characters"); [print("   ",l[:200]) for l in lines[:14]]
