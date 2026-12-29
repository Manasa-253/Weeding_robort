'use strict';
let scenarios=[], selected=0;
const field=document.querySelector('#field');
function show(index){
 selected=index;const s=scenarios[index],r=s.result;
 document.querySelectorAll('#scenarios button').forEach((b,i)=>{b.classList.toggle('active',i===index);b.setAttribute('aria-pressed',String(i===index));});
 let drawing='<defs><pattern id="soil" width="48" height="36" patternUnits="userSpaceOnUse"><circle cx="8" cy="12" r="1" fill="#71634a"/><path d="M30 22l6 2" stroke="#5a503d"/></pattern></defs><rect width="800" height="400" fill="url(#soil)"/><rect y="140" width="800" height="260" fill="#83924a" opacity=".08"/><path d="M0 140H800" stroke="#a9b58a" stroke-dasharray="6 5"/><text x="18" y="124" fill="#c5c8ad" font-size="12" font-family="monospace">WORKING REGION ↓</text>';
 for(let i=0;i<4;i++){drawing+=`<path d="M${i*200} 140V400" stroke="#837e61" opacity=".5"/><text x="${i*200+100}" y="172" text-anchor="middle" fill="#c9c8b3" font-size="12" font-family="monospace">ZONE ${i+1}</text>`;}
 for(const c of s.crops){drawing+=`<rect x="${c.x1-32}" y="${c.y1-32}" width="${c.x2-c.x1+64}" height="${c.y2-c.y1+64}" rx="5" fill="#b7dc89" fill-opacity=".09" stroke="#b7dc89" stroke-dasharray="6 4"/><rect x="${c.x1}" y="${c.y1}" width="${c.x2-c.x1}" height="${c.y2-c.y1}" rx="3" fill="#5f8b53" stroke="#bbdf93" stroke-width="2"/><text x="${c.x1-15}" y="${c.y1-43}" fill="#d1e8b2" font-size="13" font-family="monospace">crop ${Math.round(c.confidence*100)}%</text>`;}
 for(const t of r.targets){drawing+=`<path d="M${t.x-11} ${t.y}h22M${t.x} ${t.y-11}v22" stroke="#f5a678" stroke-width="3"/><circle cx="${t.x}" cy="${t.y}" r="21" fill="none" stroke="#f5a678" opacity=".3"/><text x="${t.x}" y="${t.y+43}" text-anchor="middle" fill="#f4bc97" font-size="13" font-family="monospace">~crop</text>`;}
 field.innerHTML=drawing;field.setAttribute('aria-label',s.name+'. '+s.explanation);
 document.querySelector('#zones').innerHTML=[1,2,3,4].map(z=>{const p=r.protected_zones.includes(z);return `<div class="zone ${p?'protected':''}"><small>ZONE 0${z}</small><b>${p?'Protected':'Point available'}</b></div>`;}).join('');
 document.querySelector('#explain').textContent=s.explanation;
 document.querySelector('#json').textContent=JSON.stringify(r,null,2);
}
document.querySelector('#download').addEventListener('click',()=>{if(!scenarios.length)return;const url=URL.createObjectURL(new Blob([JSON.stringify(scenarios[selected],null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`weeding-robot-scenario-${selected+1}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
fetch('scenarios.json').then(r=>{if(!r.ok)throw Error('Scenario file could not load');return r.json();}).then(data=>{scenarios=data;const host=document.querySelector('#scenarios');data.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s.name;b.addEventListener('click',()=>show(i));host.append(b);});show(0);}).catch(()=>{document.querySelector('#explain').textContent='Scenarios could not load. Please refresh the page or serve the demo through a local HTTP server.';});
