"""Real Pi on small coding tasks with hidden tests, at different thinking levels: right or wrong, time, tokens thought and written.
A level can carry a temperature: LEVELS=high@1.0+high@0.6 (1.0 without one).  Commands get the limit of ../pi/command-limit.ts.

    python3 level_agent.py NAME[:ENV=V,--flag=V,RUNS=3,LEVELS=low+medium+high,TASKS=calc+cron]
Pi runs in a sandbox (bwrap) that can only write to the task's own folder; the tests are copied in after Pi has finished.
"""
import sys,shutil,glob,collections
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); RUNS=int(e.pop('RUNS','3')); LEVELS=e.pop('LEVELS','low+medium+high').split('+'); ONLY=e.pop('TASKS','')
TASKS={
'calc':("Write calc.py with a function evaluate(text) that computes an arithmetic expression without using eval, exec or ast. Numbers may have decimals; operators + - * / // % and ** ; parentheses; unary minus and plus. Precedence and associativity are exactly those of Python (for example -2**2 is -4 and 2**-1 is 0.5). Spaces may be anywhere between tokens. Anything invalid raises ValueError, division by zero raises ZeroDivisionError.",{},
'''from calc import evaluate as v
for t in ["1+2*3","-2**2","2**-1","2**3**2","(1+2)*-3","7//2*2","-7//2","-7%3","7%-3","--3","+-+4","1.5*4","10-4-3","2*-3**2",".5+.5","((2))","100/8/2","-(-(1))","3-+2","2**-2**2"," 1 +  2 "]: assert abs(v(t)-eval(t.strip()))<1e-9,t
for t in ["","1+","(1","1)","1 2","a","1..2","*3","2 ** ","()","1 + + ","3 $ 4"]:
    try: v(t)
    except ValueError: continue
    raise AssertionError("accepted "+repr(t))
for t in ["1/0","1//0","1%0"]:
    try: v(t)
    except ZeroDivisionError: continue
    raise AssertionError(t)
'''),
'cron':("Write cron.py with a function next_run(expr, after) that returns the first datetime strictly later than the datetime `after` (seconds and microseconds are 0 in the result) that matches the 5-field cron expression expr: minute hour day-of-month month day-of-week. Each field supports *, numbers, lists a,b, ranges a-b and steps */n and a-b/n. Day of week: 0 and 7 are Sunday, 1 is Monday. As in real cron: when both day fields are restricted (do not start with *), a day matches if either of them matches. Raise ValueError for invalid expressions and when nothing matches within 8 years. It must be fast enough for rare dates.",{},
'''from cron import next_run as n
from datetime import datetime as D
import time
def c(e,a,b): r=n(e,D(*a)); assert r==D(*b),(e,a,r)
c("* * * * *",(2026,1,1,0,0),(2026,1,1,0,1)); c("*/15 * * * *",(2026,1,1,0,46,30),(2026,1,1,1,0)); c("0 9 * * 1-5",(2026,12,25,9,0),(2026,12,28,9,0))
c("0 0 29 2 *",(2026,1,1),(2028,2,29)); c("30 4 1,15 * 5",(2026,12,2),(2026,12,4,4,30)); c("0 0 * * 7",(2026,12,26),(2026,12,27)); c("0 0 * * 0",(2026,12,26),(2026,12,27))
c("5-20/5 3 * * *",(2026,1,1,3,10,1),(2026,1,1,3,15)); c("59 23 31 12 *",(2026,12,31,23,59),(2027,12,31,23,59)); c("0 0 13 * 5",(2026,3,1),(2026,3,6)); c("0 12 * 2 *",(2026,3,1),(2027,2,1,12,0)); c("0 0 */2 * 1",(2026,12,1),(2026,12,7))
t=time.time(); c("0 0 29 2 *",(2028,2,29),(2032,2,29)); assert time.time()-t<5
for b in ["* * * *","60 * * * *","* 24 * * *","* * 0 * *","a * * * *","* * * 13 *","*/0 * * * *","* * * * 8","0 0 30 2 *","5-1 * * * *"]:
    try: n(b,D(2026,1,1))
    except ValueError: continue
    raise AssertionError("accepted "+b)
'''),
'cache':("cache.py has bugs: users report values that come back after they expired, the wrong entry being thrown out, and a size that is wrong. Fix the class so that it does what its docstring says. Do not change the interface.",{'cache.py':'''import time

class TTLCache:
    """At most `size` entries, each valid for `ttl` seconds after it was last SET.

    get(key, default=None): the value, or default when missing or expired.  A hit makes the entry the most recently used; it does not extend its life.
    set(key, value): adds or replaces; when full, expired entries go first, then the least recently used one.  Replacing never throws another entry out.
    len(cache): the number of entries that are not expired.  delete(key): True when a valid entry was removed.
    An entry is expired when `ttl` seconds or more have passed.  `clock` is only for tests.
    """
    def __init__(self, size, ttl, clock=time.monotonic):
        self.size, self.ttl, self.clock = size, ttl, clock
        self.data = {}

    def get(self, key, default=None):
        entry = self.data.get(key)
        if entry is None:
            return default
        value, stamp = entry
        if self.clock() - stamp > self.ttl:
            return default
        self.data[key] = (value, self.clock())
        return value or default

    def set(self, key, value):
        if len(self.data) >= self.size:
            oldest = min(self.data, key=lambda k: self.data[k][1])
            del self.data[oldest]
        self.data[key] = (value, self.clock())

    def delete(self, key):
        return self.data.pop(key, None) is not None

    def __len__(self):
        return len(self.data)
'''},'''from cache import TTLCache as C
t=[0]; k=lambda:t[0]
c=C(2,10,k); c.set("a",1); t[0]=9; assert c.get("a")==1; t[0]=10; assert c.get("a") is None and len(c)==0
t[0]=0; c=C(2,10,k); c.set("a",1); t[0]=1; c.set("b",2); t[0]=2; assert c.get("a")==1; c.set("c",3); assert c.get("b") is None and c.get("a")==1 and c.get("c")==3
t[0]=0; c=C(2,10,k); c.set("a",1); c.set("b",2); c.set("a",5); assert len(c)==2 and c.get("b")==2 and c.get("a")==5
t[0]=0; c=C(2,10,k); c.set("a",1); t[0]=5; c.set("b",2); t[0]=6; c.get("a"); t[0]=11; c.set("c",3); assert c.get("b")==2 and c.get("c")==3
c=C(3,10,k); c.set("z",0); c.set("n",None); assert c.get("z",7)==0 and c.get("n",7) is None; assert c.delete("z") is True and c.delete("z") is False; t[0]+=10; assert c.delete("n") is False
t[0]=0; c=C(2,10,k); c.set("a",1); c.set("b",2); c.set("b",3); c.set("c",4); assert c.get("a") is None and c.get("b")==3
'''),
'patch':("Write patch.py with a function apply(text, diff) that applies a unified diff (as made by difflib.unified_diff or git diff, one file, any number of hunks) to text and returns the new text. When a hunk does not match at its line number, look for the nearest place where it matches, also taking into account how far earlier hunks were shifted. Raise ValueError when a hunk matches nowhere. Lines '\\\\ No newline at end of file' must be handled correctly, also when only one side has one. Hunks must never overlap or go backwards.",{},
'''import difflib,random
from patch import apply
def mk(a,b):
    o=[]
    for l in difflib.unified_diff(a.splitlines(True),b.splitlines(True),"a","b"): o.append(l if l.endswith("\\n") else l+"\\n\\\\ No newline at end of file\\n")
    return "".join(o)
r=random.Random(3)
for i in range(300):
    a=[r.choice("abcdefgh")*r.randint(1,3)+"\\n" for _ in range(r.randint(0,40))]; b=a[:]
    for _ in range(r.randint(0,6)):
        p=r.randint(0,len(b)); q=r.random()
        if q<.4: b.insert(p,"new%d\\n"%r.randint(0,99))
        elif b and p<len(b): b[p:p+1]=[] if q<.7 else ["chg%d\\n"%r.randint(0,99)]
    A="".join(a); B="".join(b)
    if r.random()<.3: A=A.rstrip("\\n")
    if r.random()<.3: B=B.rstrip("\\n")
    if A==B: continue
    assert apply(A,mk(A,B))==B,i
base="".join("line %d\\n"%i for i in range(60)); new=base.replace("line 20\\n","TWENTY\\n").replace("line 50\\n","FIFTY\\n"); d=mk(base,new)
assert apply("x\\ny\\nz\\n"+base,d)=="x\\ny\\nz\\n"+new
try: apply("nothing\\n",d)
except ValueError: pass
else: raise AssertionError("no error")
'''),
'justify':("Write justify.py with a function justify(text, width) that returns the text as a list of lines, fully justified: words are separated by white space in the input; each line takes as many words as fit; extra spaces are spread as evenly as possible, the left gaps get one more; the last line of every paragraph and lines with one word are left-aligned without spaces at the end. Paragraphs are separated by one or more blank lines in the input and by exactly one empty string in the result. A word longer than the width is cut into pieces of exactly width characters, starting on a new line; its last piece can be followed by other words. Empty text gives [].",{},
'''from justify import justify as j
assert j("This is an example of text justification.",16)==["This    is    an","example  of text","justification."]
assert j("",5)==[] and j("  \\n \\n",5)==[]
assert j("a b\\n\\n\\n  \\nc",5)==["a b","","c"]
assert j("aaaaaaaaaa bb cc",4)==["aaaa","aaaa","aa","bb","cc"] or j("aaaaaaaaaa bb cc",4)==["aaaa","aaaa","aa","bb","cc"]
assert j("xx aaaaaaa bb c",5)==["xx","aaaaa","aa bb","c"]
assert j("what must be acknowledgment shall be",16)==["what   must   be","acknowledgment","shall be"]
assert j("a\\nb c",9)==["a b c"] and j("abcde f",5)==["abcde","f"]
assert j("a b c d e",7)==["a b c d","e"] and j("aa b c dddd",8)==["aa  b  c","dddd"]
'''),
'ledger':("The program in shop.py has a report that is wrong for some inputs. Run it, find out why total_by_customer() and top() differ from what README.md says, and fix every bug you find. Do not change the format of the input.",{'README.md':'''# Shop report

`load(lines)`: one order per line, `date;customer;amount;currency`.  Lines that are empty or start with `#` are skipped.  Amounts use a comma or a point for decimals
and may have points or spaces between thousands (`1.234,50`, `1 234.50`, `1,5`, `1.234` is one thousand two hundred thirty-four when exactly three digits follow a single point).
A refund has a minus in front.  Customer names are compared without upper/lower case and without spaces around them; the first spelling is shown.
`total_by_customer(orders, rates)`: a dict of the totals in EUR (`rates["USD"]` is the value of 1 USD in EUR; EUR is always 1), rounded to cents, half up, once at the end.
`top(totals, n)`: the n customers with the highest totals as (name, total); equal totals in the order of the names (without upper/lower case).
''','shop.py':'''def number(text):
    text = text.strip().replace(" ", "")
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    return float(text)

def load(lines):
    orders = []
    for line in lines:
        if not line or line[0] == "#":
            continue
        date, customer, amount, currency = line.split(";")
        orders.append((date, customer, number(amount), currency))
    return orders

def total_by_customer(orders, rates):
    totals = {}
    for date, customer, amount, currency in orders:
        value = round(amount * rates.get(currency, 1), 2)
        totals[customer] = totals.get(customer, 0) + value
    return totals

def top(totals, n):
    return sorted(totals.items(), key=lambda x: x[1], reverse=True)[:n]

if __name__ == "__main__":
    data = ["2026-01-02;Mara;1.234,50;EUR", "2026-01-03;mara ;1.234;EUR", "2026-01-03;Jon;10,005;USD", "  ", "2026-01-04;Abe;-5;EUR"]
    print(top(total_by_customer(load(data), {"USD": 0.9}), 3))
'''},'''from shop import *
R={"USD":0.5}
f=lambda *l:{k:float(v) for k,v in total_by_customer(load(l),R).items()}
assert f("d;Mara;1.234,50;EUR","d; mara ;1.234;EUR")=={"Mara":2468.5}
assert f("d;A;1 234.50;EUR","","   \\n","# x","d;a;-34.50;EUR\\n")=={"A":1200.0}
assert f("d;A;0.01;USD","d;A;0.01;USD")=={"A":0.01}
assert f("d;A;1.005;EUR")=={"A":1005.0} and f("d;A;1,005;EUR")=={"A":1.01} and f("d;A;12.5;EUR")=={"A":12.5} and f("d;A;1.234.567;EUR")=={"A":1234567.0}
assert [x[0] for x in top({"b":1,"A":1,"c":2},3)]==["c","A","b"] and len(top({"b":1,"A":1},1))==1
assert f("d;A;2.675,00;EUR")=={"A":2675.0} and f("d;A;0,125;EUR")=={"A":0.13} and f("d;A;-1.234;EUR")=={"A":-1234.0}
''')}
if ONLY: TASKS={k:v for k,v in TASKS.items() if k in ONLY.split('+')}
c=config(e); N=sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/v*/bin')))[-1]; W=D/f'{name}.tasks'; shutil.rmtree(W,ignore_errors=True); W.mkdir(); p=None; T=collections.defaultdict(list)
def agent(t):
    A=W/f'agent-{t}'
    if not A.exists():
        A.mkdir(); (A/'models.json').write_text(json.dumps({"providers":{"local":{"baseUrl":f"http://127.0.0.1:{PORT}/v1","api":"openai-completions","apiKey":"none","models":[{"id":'qwen4-35b-a3b-ud-q4_k_xl',"name":"lab","reasoning":True,"input":["text"],"contextWindow":262144,"maxTokens":32768,"samplingParams":{"temperature":float(t),"top_p":0.95,"top_k":20,"min_p":0.0}}]}}})); (A/'settings.json').write_text('{}')
    return A
try:
    p,_=start(c,name,1)
    for run in range(RUNS):
        for task,(what,files,test) in TASKS.items():
            for level in LEVELS[run%len(LEVELS):]+LEVELS[:run%len(LEVELS)]:
                w=W/f'{task}-{level}-{run}'; w.mkdir(); [(w/f).write_text(x) for f,x in files.items()]; t=time.time()
                try: r=subprocess.run(['bwrap','--ro-bind','/','/','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--bind',str(W),str(W),'--unshare-pid','--die-with-parent',N+'/pi','--mode','json','--no-session','--model','local/qwen4-35b-a3b-ud-q4_k_xl','--thinking',level.split('@')[0],'--extension',str(ENGINE/'7800xt/pi/command-limit.ts'),'-p',what],cwd=w,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=300,env={**os.environ,'PATH':N+':'+os.environ['PATH'],'COMMAND_LIMIT':'60','PI_CODING_AGENT_DIR':str(agent((level+'@1.0').split('@')[1])),'PI_OFFLINE':'1'}).stdout
                except subprocess.TimeoutExpired as x: r=(x.stdout or b'').decode()
                t=time.time()-t; (w/'log.jsonl').write_text('\n'.join(l for l in r.split('\n') if '_update"' not in l)); out=think=turns=0
                for l in r.split('\n'):
                    if '"message_end"' not in l: continue
                    m=json.loads(l).get('message',{})
                    if m.get('role')!='assistant': continue
                    n=m['usage']['output']; q=[len(y.get('thinking') or y.get('text') or json.dumps(y.get('arguments',''))) for y in m['content']]; h=sum(len(y.get('thinking','')) for y in m['content'] if y['type']=='thinking')
                    turns+=1; out+=n; think+=n*h/max(1,sum(q))
                (w/'hidden_test.py').write_text(test); z=subprocess.run(['bwrap','--ro-bind','/','/','--dev','/dev','--unshare-net','python3','-B','hidden_test.py'],cwd=w,capture_output=True,text=True,timeout=60) if turns else None
                ok=bool(z and z.returncode==0); T[level].append((task,ok,t,out,think,turns)); print(f"{task:8s} {level:9s} {'right' if ok else 'WRONG'} {t:6.1f} s  {out:6d} written, {think:6.0f} thought, {turns} answers   {'' if ok or not z else (z.stderr.strip().split(chr(10)) or [''])[-1][:110]}",flush=True)
    print()
    for l in LEVELS: v=T[l]; k=len(v); print(f"{l:9s} right {sum(x[1] for x in v)} of {k}, {sum(x[2] for x in v)/k:.1f} s a task, {sum(x[3] for x in v)/k:.0f} written, {sum(x[4] for x in v)/k:.0f} of it thought; per task {({a:sum(x[1] for x in v if x[0]==a) for a in TASKS})}")
finally:
    if p: stop(p)
