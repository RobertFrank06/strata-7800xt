// How often would chat-front.ts still make the engine read a recorded Pi chat again?  Offline, prints sizes only.
//     node --experimental-strip-types front_replay.mjs /full/path/chat-front.ts FOLDER_FOR_TEMPORARY_FILES
import {readFileSync,readdirSync,mkdtempSync} from 'node:fs'; import {join} from 'node:path'; import {homedir,tmpdir} from 'node:os';
process.env.PI_CODING_AGENT_DIR=mkdtempSync(join(process.argv[3],'pi-'));
const mod=await import(process.argv[2]);
const root=join(homedir(),'.pi/agent/sessions'); let sys=0;
for(const d of readdirSync(root)) for(const f of readdirSync(join(root,d)).filter(f=>f.endsWith('.jsonl'))){
  const E=readFileSync(join(root,d,f),'utf8').split('\n').filter(Boolean).flatMap(l=>{try{return[JSON.parse(l)]}catch{return[]}});
  if(!E.some(e=>e.message?.role==='system')) continue;
  const h={}; let branch=[],level='high'; mod.default({on:(n,g)=>h[n]=g,events:{on(){}},getThinkingLevel:()=>level});
  let msgs=[],prev=null; const out=[];
  for(const e of E){
    if(e.type==='thinking_level_change') level=e.thinkingLevel;
    branch.push(e);
    if(e.type==='compaction'){ const i=branch.findIndex(b=>b.id===e.firstKeptEntryId); const kept=i>=0?branch.slice(i).filter(b=>b.message&&b.message.role!=='system').map(b=>b.message):[];
      const s=msgs.filter(m=>m.role==='system'); msgs=[...s,{role:'user',content:e.summary,timestamp:Date.parse(e.timestamp)},...kept]; prev=null; continue; }
    const m=e.message; if(!m) continue;
    if(m.role==='assistant'&&msgs.length){
      const r=h.context_with_system({messages:msgs},{model:{id:'qwen4-x',baseUrl:'http://127.0.0.1:1'},sessionManager:{getBranch:()=>branch}});
      if(r){ const now=r.messages.map(x=>JSON.stringify([x.role,x.content,x.sections,x.toolsAdded?.map(t=>t.name+JSON.stringify(t.parameters)+t.description)])); 
        if(prev){ let k=0; while(k<prev.length&&k<now.length&&prev[k]===now[k])k++; if(k<prev.length){ const ch=prev.slice(k).reduce((a,x)=>a+x.length,0); const s=msgs.filter(m=>m.role==='system'); const l=s.at(-1);
          if(ch>8000) out.push(`${e.timestamp.slice(0,16)} differs at message ${k} of ${prev.length}, ${ch} chars behind; ${r.messages[k]?.role}; last change: tools ${JSON.stringify(l.toolsAdded??[]).length}, sections ${Object.entries(l.sections??{}).map(([a,b])=>a+' '+(b?.length??0))}`);} }
        prev=now; } }
    msgs.push(m); if(m.role==='system') sys++;
  }
  if(out.length) console.log(f.slice(0,19),out.length,'\n   '+out.join('\n   '));
}
console.log('system messages',sys);
