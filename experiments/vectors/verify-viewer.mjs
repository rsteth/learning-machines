import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
const html=fs.readFileSync(process.argv[2]||'viewer.html','utf8');
const key=/<script type="application\/json" id="data">([^]*?)<\/script><script>([^]*?)<\/script>/u;
const [,payload,code]=html.match(key);
const data=JSON.parse(payload);
assert.equal(data.examples.length,data.settings.n);
assert.equal(data.examples.map(x=>x.id).length,new Set(data.examples.map(x=>x.id)).size);
const table=new Map();
let painted=0;
class Element{
 constructor(){this.children=[];this.dataset={};this.style={};this.attributes={};this.value='0';}
 append(...x){this.children.push(...x);}
 replaceChildren(...x){this.children=x;}
 setAttribute(k,v){this.attributes[k]=v;}
 getContext(){return {fillRect(){painted++}};}
}
function elem(key){if(!table.has(key))table.set(key,new Element());return table.get(key);}
elem('data').textContent=payload;
vm.runInNewContext(code,{document:{getElementById:elem,querySelector:()=>elem('data'),createElement:()=>new Element()}});
assert.equal(elem('case').children.length,data.settings.n);
assert.equal(elem('lanes').children.length,Object.keys(data.stats).length);
for(const k of Object.keys(data.stats)){
 let count=0;
 for(const row of data.examples){
  const order=row.scores[k].map((value,i)=>({value,i})).sort((a,b)=>a.value-b.value||a.i-b.i);
  const rank=order.findIndex(o=>o.i===row.gold)+1;
  assert.equal(rank,row.ranks[k]);if(rank===1)count++;
 }
 assert.equal(count,data.stats[k].hits);
 const button=elem('lanes').children.find(b=>b.dataset.lane===k);button.onclick();
 elem('case').value=String(data.examples.length-1);elem('case').onchange();
 assert.equal(button.attributes['aria-pressed'],true);
 assert.equal(elem('query').textContent,data.examples.at(-1).query);
 assert.equal(elem('rank').children.length,data.settings.choices);
 assert.equal(elem('rank').children.filter(e=>e.className.includes('gold')).length,1);
}
assert(painted>0);
console.log('Verified all dialect controls, sample switching, heatmap rendering and independently recomputed ranks.');
