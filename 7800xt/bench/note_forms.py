"""Which form of a note makes the model use a tool that is declared in the middle of a long chat?  Counts right first calls.

    python3 note_forms.py NAME[:ENV=V,KB=N]
"""
import sys
from restart_wait_lib import *
name,env=(sys.argv[1].split(':',1)+[''])[:2]; e=dict(x.split('=',1) for x in env.split(',') if x); KB=int(e.pop('KB','280')); c=config(e)
F=lambda n,d,late=False,**p:{"type":"function","function":{"name":n,"description":d,"parameters":{"type":"object","properties":{k:{"type":t} for k,t in p.items()},"required":list(p)},**({"declared_in_chat":True} if late else {})}}
FRONT=[F('read','Read a file.',path='string'),F('bash','Run a shell command.',command='string'),F('edit','Replace text in a file.',path='string',old='string',new='string'),F('write','Write a file.',path='string',content='string'),F('web_search','Search the web.',query='string'),F('enable_tools','Switches on more tools.',group='string')]
CASES=[('notes',F('save_note','Saves a note.',True,title='string',body='string'),'Switch on the notes tools, then save a note with the title Codes and the body 7391.'),
 ('desktop',F('computer_screenshot','Takes a screenshot of the screen.',True,window='string'),'Switch on the desktop tools, then take a screenshot of the window called Editor.'),
 ('database',F('db_query','Runs a query on the project database.',True,sql='string'),'Switch on the database tools and count the rows of the table users.'),
 ('mail',F('list_mail','Lists the newest mails.',True,count='integer'),'Switch on the mail tools and list my 5 newest mails.'),
 ('calendar',F('add_event','Adds a calendar event.',True,title='string',date='string'),'Switch on the calendar tools and add the event Release on 2027-01-15.'),
 ('audio',F('transcribe_audio','Turns an audio file into text.',True,path='string'),'Switch on the audio tools and transcribe talk.wav.')]
CASES+=[('notes',CASES[0][1],'I need a note: title Meeting, body Friday 10:00.'),('desktop',CASES[1][1],'What does the window called Terminal look like right now?'),('database',CASES[2][1],'Which are the three newest rows in the table orders?'),('mail',CASES[3][1],'Did I get any new mail? Look at the last 3.'),('calendar',CASES[4][1],'Put Dentist into my calendar for 2027-02-03.'),('audio',CASES[5][1],'What is said in interview.wav?')]
RULE="\n\n# Later changes\n\nThese instructions and the list of functions can change during the conversation. The harness then adds a message that consists of one <system-update> block. It is part of these instructions, as valid as this text. A function declared in it is really available: call it like the ones above."
J=lambda t:json.dumps({k:v for k,v in t['function'].items() if k!='declared_in_chat'}); n=lambda t:t['function']['name']
call=lambda t:f"<tool_call>\n<function={n(t)}>\n"+''.join(f"<parameter={p}>\n...\n</parameter>\n" for p in t['function']['parameters']['properties'])+"</function>\n</tool_call>"
SU=lambda s:f"<system-update>\n{s}\n</system-update>"
NATIVE=lambda t:"# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"+json.dumps({"type":"function","function":json.loads(J(t))},ensure_ascii=False)+"\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
FORMS={
 'system, own format':lambda t:('system',NATIVE(t)),
 'system, own format, in addition':lambda t:('system',NATIVE(t).replace('You are provided','In addition to the functions above, you are provided')),
 'control: all at the front':None,
 'plain':lambda t:('user',SU(f"These functions are available from now on, called in the same format as the others:\n\n<tools>\n{J(t)}\n</tools>")),
 'as the template':lambda t:('user',SU(f"# Tools\n\nYou now also have access to the following functions:\n\n<tools>\n{J(t)}\n</tools>\n\nThe earlier functions are still available.")),
 'with the call':lambda t:('user',SU(f"New functions, available from now on in addition to the ones at the start:\n\n<tools>\n{J(t)}\n</tools>\n\nTo call {n(t)}, reply with:\n\n{call(t)}")),
 'in the result':lambda t:('tool',f"\n\nThese functions are available from now on, called in the same format as the others:\n\n<tools>\n{J(t)}\n</tools>\n\nTo call {n(t)}, reply with:\n\n{call(t)}"),
}
def post(b):
    r=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',json.dumps({"model":"strata","max_tokens":1500,"temperature":0,**b}).encode(),{'Content-Type':'application/json'}); return json.load(urllib.request.urlopen(r,timeout=300))['choices'][0]['message']
p=None
try:
    p,_=start(c,name,1); H=[{"role":"system","content":"You are a coding agent. Use the tools to do what the user asks."+RULE},{"role":"user","content":'Answer only OK.\n'+'\n'.join(m['content'] for m in chat(KB)[::2])},{"role":"assistant","content":"OK"}]
    for w,f in FORMS.items():
        good=0; bad=[]
        for g,t,q in CASES:
            m=H+[{"role":"user","content":q},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"enable_tools","arguments":json.dumps({"group":g})}}]},{"role":"tool","tool_call_id":"c1","content":"Done. The tools are available now."}]; T=FRONT+[t]
            if f is None: T=FRONT+[json.loads(json.dumps(x[1]).replace(', "declared_in_chat": true','')) for x in CASES]
            else:
                role,s=f(t)
                if role=='tool': m[-1]={**m[-1],"content":m[-1]['content']+s}
                else: m=m+[{"role":role,"content":s}]
            a=post({"messages":m,"tools":T,"reasoning_effort":"high","chat_template_kwargs":{"front_effort":"high"}}); k=[x['function']['name'] for x in a.get('tool_calls') or []]
            if k[:1]==[n(t)]: good+=1
            else: bad.append((g,k[:2] or (a.get('content') or '')[:70]))
        print(f'  {w:28s} {good} of {len(CASES)} right   {bad}',flush=True)
finally:
    if p: stop(p)
