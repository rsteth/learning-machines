"""Train and test iterative feedback only if the matched text-positive gate passed."""
import json,sys,hashlib,time
from pathlib import Path
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
# Load the two helpers by file so both scripts may share run.py filenames.
import importlib.util
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
pil=module('pilot',here.parent/'run.py')
ros=module('rosetta_run',here/'run.py')
labels=ros.labels
@torch.inference_mode()
def main():
 variant=here/'v2' if '--v2' in sys.argv else here
 if variant!=here:ros.template=module('rosetta_v2',here/'v2.py').template
 previous=(variant/'results.json').read_bytes()
 p=json.loads(previous)
 out=dict(prior_sha256=hashlib.sha256(previous).hexdigest(),gate=p['pass_gate'])
 result=variant/'rollout.json'
 if not p['pass_gate']['passed']:
  out.update(status='not run',reason='Matched text one-hop gate failed; do not train recurrence against this benchmark.')
  result.write_text(json.dumps(out,indent=2)); print(out);return
 torch.set_num_threads(4)
 dev=torch.device(p['device']); dt=torch.float16 if dev.type=='mps' else torch.float32
 tok,q=pil.load('receiver',dev,dt); E=q.get_input_embeddings()
 ix=torch.tensor([ros.one(tok,s) for s in labels],device=dev); lex=E(ix)
 enc=lambda s:ros.enc(tok,s)
 kind=p['template']
 def process(graphs,soft):
  groups={}; ret={}
  for i,g in enumerate(graphs):
   a,b=ros.template(kind,g); aa,bb=enc(a),enc(b); groups.setdefault((len(aa),len(bb)),[]).append((i,aa,bb))
  for (loc,_),group in groups.items():
   for j in range(0,len(group),8):
    gg=group[j:j+8]; ii=[i for i,_,_ in gg]
    inp=torch.tensor([a+[ros.one(tok,'A')]+b for _,a,b in gg],device=dev)
    emb=E(inp); emb[:,loc]=soft[ii].to(dev,dt)@lex
    h=q.model(inputs_embeds=emb,use_cache=False).last_hidden_state[:,-1]
    for i,v in zip(ii,h):ret[i]=v
  return torch.stack([ret[i] for i in range(len(graphs))])
 onehot=lambda nodes:torch.nn.functional.one_hot(torch.tensor([labels.index(x) for x in nodes]),8).float()
 def native(h):return q.lm_head(h).float().index_select(1,ix).softmax(-1).cpu()
 seen=set(r['signature'] for r in p['examples'])
 # This held-out evaluation uses uniformly shuffled 8-node cycles. No training
 # graph matches the evaluation family (the calibration maps have branches).
 tr=ros.make(31001,96,seen);tg=[];tx=[];ty=[]
 for r in tr:
  for a,b in r['target']:
   tg.append(r['target']);tx.append(a);ty.append(b)
 raw=process(tg,onehot(tx)).float().cpu()
 mu,sd,ym,W=pil.ridges(raw,onehot(ty),16)
 def fitted(h):return (((h.float().cpu()-mu)/sd)@W+ym).mul(4).softmax(-1)
 rng=__import__('random').Random(58013);maps=[]; starts=[]; oracle=[]
 for n in range(48):
  path=list(labels);rng.shuffle(path)
  edges=list(zip(path,path[1:]+path[:1]));rng.shuffle(edges)
  maps.append(edges);starts.append(path[0]);oracle.append(path[1:4])
 types=['native_hard','native_soft','fitted_hard','fitted_soft','noise']
 counts={}; traces={}
 for lane in types:
  P=onehot(starts); traces[lane]=[]
  for i in range(3):
   h=process(maps,P)
   if lane=='noise':
    gen=torch.Generator().manual_seed(1770+i); P=torch.rand((len(maps),8),generator=gen);P/=P.sum(1,keepdim=True)
   elif lane.startswith('fitted'):P=fitted(h)
   else:P=native(h)
   guess=[labels[k] for k in P.argmax(1).tolist()]
   traces[lane].append(dict(prediction=guess,weights=P.tolist(),correct=sum(x==y[i] for x,y in zip(guess,oracle))))
   if lane.endswith('hard'):P=onehot(guess)
  counts[lane]=[x['correct'] for x in traces[lane]]
 out.update(status='complete',train_hops=len(tg),test_family='directed cycles, trained on branching maps',
    test_seed=58013,counts_by_hop=counts,examples=[dict(map=g,start=s,oracle=o) for g,s,o in zip(maps,starts,oracle)],steps=traces,
    note="Frozen Qwen reads target graph each hop. The fitted lane uses a supervised ridge head to update the named eight-coordinate state; soft feedback chooses no intermediate token. Not autonomous unrestricted latent reasoning.")
 result.write_text(json.dumps(out,indent=2))
 print(json.dumps({k:v for k,v in out.items() if k not in ('examples','steps')},indent=2))
if __name__=='__main__': main()
