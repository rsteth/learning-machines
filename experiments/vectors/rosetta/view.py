"""Build an offline trace explorer from actual recorded scores."""
import hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'v2' if '--v2' in sys.argv else root
data=json.loads((out/'results.json').read_text())
if out!=root: assert data['wrapper_sha256']==hashlib.sha256((root/'v2.py').read_bytes()).hexdigest()
assert len(data['examples'])==data['n']==64
assert data['run_sha256']==hashlib.sha256((root/'run.py').read_bytes()).hexdigest()
data['names']=list(data['metrics'])
rp=out/'rollout.json'
if rp.exists():
    rr=json.loads(rp.read_text())
    assert rr['prior_sha256']==hashlib.sha256((out/'results.json').read_bytes()).hexdigest()
    if rr['status']=='complete': data['rollout']=rr['counts_by_hop']
doc='''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rosetta steps · Neuralese Lab</title>
<style>
:root{color-scheme:light dark;--paper:#f6f3eb;--ink:#25241d;--line:#b9b7ab;--green:#176d51;--blue:#355baa;--sub:#5e6056}
@media(prefers-color-scheme:dark){:root{--paper:#151915;--ink:#ecefe6;--line:#505950;--green:#8addb5;--blue:#abc4fb;--sub:#b3bcb0}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 system-ui}main{max-width:880px;margin:auto;padding:34px 20px}h1{font-size:clamp(35px,8vw,66px);line-height:1.04;margin:.6rem 0;letter-spacing:-.06em}.mono,select,footer{font-family:ui-monospace,monospace}.k{color:var(--green);border-bottom:1px solid var(--line);padding-bottom:10px}.scope,.note{color:var(--sub)}section{margin:24px 0}.controls{display:flex;gap:14px;flex-wrap:wrap}label{display:flex;flex-direction:column;gap:4px}select{padding:8px;color:var(--ink);background:var(--paper);max-width:min(300px,80vw)}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.card{border:1px solid var(--line);padding:12px;min-height:103px}.card b{color:var(--green)}.chart .row{display:grid;grid-template-columns:25px 1fr 80px;gap:8px;align-items:center;margin:3px 0}.track{border-bottom:1px solid var(--line);height:13px}.fill{height:11px;background:var(--blue)}.ok .fill{background:var(--green)}.ok{font-weight:bold}.stats{display:grid;grid-template-columns:minmax(130px,1fr) 1fr;max-width:625px;border-bottom:1px solid var(--line);gap:10px}.stats span:last-child{text-align:right}footer{border-top:1px solid var(--line);padding-top:10px;font-size:.75rem}@media(max-width:600px){.cards{grid-template-columns:1fr}.card{min-height:0}}
</style>
<main><div class="k mono">NEURALESE LAB / 03</div>
<h1>Replace the checkpoint</h1>
<p class="scope">Could a new model use a supplied intermediate node, instead of copying an answer? This test starts with a labeled checkpoint. It does not ask a donor to discover the checkpoint independently.</p>
<div class="controls"><label>Held-out map<select id="case"></select></label><label>Message path<select id="mode"></select></label></div>
<section class="cards"><div class="card"><b>Target route</b><div id="target"></div></div><div class="card"><b>Donor route</b><div id="donor"></div></div><div class="card"><b>Expected mixed route</b><div id="mixed"></div></div></section>
<div class="note" id="edges"></div>
<section><h2>Which next node?</h2><p id="actual" aria-live="polite"></p><div class="chart" id="chart"></div><p class="note">Model score among eight allowed answer tokens, not calibrated confidence. Green marks the expected answer for this path.</p></section>
<section><h2>All 64 held-out maps</h2><p id="gate"></p><div id="stats"></div></section>
<section id="rollout" hidden><h2>Three steps on new graphs</h2><p class="note">Correct at hop 1 / 2 / 3, out of 48. Frozen Qwen rereads the map at each step. Soft lanes keep weights over all eight nodes; hard lanes pick one symbol before continuing.</p><div id="hopstats"></div></section><footer>Both LLMs frozen. Supervised ridge decoder into eight predefined named coordinates. Model activations are not text transcripts.</footer></main>
<script type="application/json" id="data">DATA_TOKEN</script><script>
const D=JSON.parse(document.getElementById("data").textContent), $=x=>document.getElementById(x);
const pretty={text_original:"Text · untouched",text_swap:"Text · donor checkpoint",text_edited:"Text · recipient edge edited",exact_embedding_swap:"Exact token embedding · donor checkpoint",qwen_untranslated_swap:"Raw Qwen state · donor checkpoint"};
const display=k=>pretty[k]??k.replace("qwen_","Qwen lexicon · ").replace("smol_","SmolLM2 lexicon · ").replace("edited","recipient edge edited").replace("swap","donor checkpoint").replace("permuted","wrong lexicon").replace("sham","sham swap").replace("original","untouched");
function el(tag,text,cls){let e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;}
D.examples.forEach((r,i)=>{$('case').append(new Option("Map "+(i+1),i))});D.names.forEach(k=>$('mode').append(new Option(display(k),k)));
$('mode').value='smol_swap'; $('gate').textContent="Text gate: "+(D.pass_gate.passed?"passed":"failed")+" (at least "+D.pass_gate.text_min_per_lane+" correct in each matched text lane).";
for(const [k,v] of Object.entries(D.metrics)){const r=el('div',undefined,'stats');r.append(el('span',display(k)),el('span',v+'/'+D.n));$('stats').append(r)}
if(D.rollout){ $('rollout').hidden=false; for(const [k,v] of Object.entries(D.rollout)){ const a=el('div',undefined,'stats');a.append(el('span',k.replace('_',' ')),el('span',v.join(' / ')));$('hopstats').append(a); } }
function draw(){const i=+$('case').value,k=$('mode').value,e=D.examples[i],p=D.scores[k][i],g=D.expected[k][i],pop=p.indexOf(Math.max(...p));
const chain=(...x)=>x.join(' → ');const follow=(map,x)=>map.find(row=>row[0]===x)[1];
$('target').textContent=chain(e.start,follow(e.target,e.start),e.target_state,e.target_answer);
$('donor').textContent=chain(e.start,follow(e.donor,e.start),e.donor_state,e.donor_answer);
$('mixed').textContent=e.donor_state+' → '+(k.includes("edited")?e.edited_mixed:e.mixed)+' in the recipient map';
$('edges').textContent='Recipient map: '+(k.includes('edited')?e.edited:e.target).map(x=>x.join('→')).join(' · ');
$('actual').textContent='Qwen chose '+D.options[pop]+'. Expected '+g+' for this condition.';
$('chart').replaceChildren(...p.map((v,j)=>{const l=D.options[j],row=el('div',undefined,'row'+(l===g?' ok':'')),track=el('div',undefined,'track'),bar=el('div',undefined,'fill');bar.style.width=(100*v).toFixed(2)+"%";track.append(bar);row.append(el('b',l),track,el('span',(100*v).toFixed(1)+'%'));return row}));
} $('case').onchange=draw;$('mode').onchange=draw;draw();
</script>'''
assert doc.count('DATA_TOKEN')==1
(out/'viewer.html').write_text(doc.replace('DATA_TOKEN',json.dumps(data,ensure_ascii=True).replace('<','\\u003c')))
