"""Inspectable eight-coordinate state transport. No benchmark code is executed."""
import json,random,sys,hashlib,time
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from run import load,ridges
labels='ABCDEFGH'
def enc(tok,text):return tok.encode(text,add_special_tokens=False)
def one(tok,s):
 r=enc(tok," "+s);assert len(r)==1,(s,r);return r[0]
def make(seed,n,forbidden):
 r=random.Random(seed); out=[]
 while len(out)<n:
  gs=list(labels);r.shuffle(gs);a,b,c,d,e,f,g,h=gs
  key=''.join(gs)
  if key in forbidden:continue
  forbidden.add(key)
  # Two disjoint receiver continuations plus donor endpoint; distractors don't replace them.
  t=[(a,b),(b,c),(c,d),(e,f),(f,a),(d,b),(g,c),(h,d)];r.shuffle(t)
  alt=[(x,h if x==e else y) for x,y in t]
  donor=[(a,b),(b,e),(e,g),(c,b),(d,c),(f,a),(g,b),(h,d)];r.shuffle(donor)
  out.append(dict(target=t,edited=alt,donor=donor,start=a,target_state=c,donor_state=e,target_answer=d,donor_answer=g,mixed=f,edited_mixed=h,signature=key))
 return out
def context(edges):return ",".join(x+":"+y for x,y in edges)
def template(kind,edges):
 if kind=="demo":
  return "Find the next node in the map. Example: Q:R,R:T,T:Q. At R -> T.\nMap: "+context(edges)+".\nAt", " ->"
 return "Each line gives a directed edge. Follow exactly one edge.\n"+"\n".join(x+" -> "+y for x,y in edges)+"\nStart at","\nNext node:"
@torch.inference_mode()
def main():
 torch.set_num_threads(4); dev=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
 dt=torch.float16 if dev.type=='mps' else torch.float32
 tok,q=load('receiver',dev,dt); st,s=load('sender',dev,dt)
 starts=[];begin=time.perf_counter(); seen=set()
 tr=make(10011,96,seen); dv=make(10112,24,seen); ts=make(10213,64,seen)
 def batch_hidden(tok,model,prompts):
  result=[]
  # Group by exact token length: no padding positions or accidental final-token shifts.
  groups={}
  for i,p in enumerate(prompts):groups.setdefault(len(p),[]).append(i)
  slots={}
  for _,ii in groups.items():
   for k in range(0,len(ii),8):
    jj=ii[k:k+8]; x=torch.tensor([prompts[i] for i in jj],device=dev)
    h=model.model(input_ids=x,use_cache=False).last_hidden_state[:,-1].float().cpu()
    for i,v in zip(jj,h):slots[i]=v
  return torch.stack([slots[i] for i in range(len(prompts))])
 def announced(tok,edges,start,x):
  return enc(tok,"Route map: "+context(edges)+". Start at "+start+". At checkpoint the current node is:")+[one(tok,x)]
 def source_rows(tok,model,rows,kind):
  if kind=="target": ps=[announced(tok,r['target'],r['start'],r['target_state']) for r in rows]
  elif kind=="donor": ps=[announced(tok,r['donor'],r['start'],r['donor_state']) for r in rows]
  else: ps=[announced(tok,r['donor'],r['start'],r['target_state']) for r in rows]
  return batch_hidden(tok,model,ps)
 ix=torch.tensor([one(tok,x) for x in labels],device=dev)
 E=q.get_input_embeddings();lex=E(ix)
 def measure(rows,kind,which,state,emb=None):
  slots=[]
  for r in rows:
   p,tail=template(kind,r[which]);a=enc(tok,p);b=enc(tok,tail)
   slots.append((a,b))
  groups={}
  for i,(a,b) in enumerate(slots):groups.setdefault((len(a),len(b)),[]).append(i)
  dest={}
  for _,ii in groups.items():
   for j in range(0,len(ii),8):
    jj=ii[j:j+8]
    inp=torch.tensor([slots[i][0]+[one(tok,state[i])]+slots[i][1] for i in jj],device=dev)
    if emb is None:
     hs=q.model(input_ids=inp,use_cache=False).last_hidden_state[:,-1]
    else:
     es=E(inp);loc=len(slots[jj[0]][0]);es[:,loc]=emb[jj]
     hs=q.model(inputs_embeds=es,use_cache=False).last_hidden_state[:,-1]
    p=q.lm_head(hs).float().index_select(1,ix).softmax(-1).cpu()
    for i,v in zip(jj,p):dest[i]=v.tolist()
  return [dest[i] for i in range(len(rows))]
 correct=lambda pp,g:sum(labels[max(range(8),key=lambda j:p[j])]==x for p,x in zip(pp,g))
 def cols(rows):return dict(target=[r['target_state'] for r in rows],donor=[r['donor_state'] for r in rows],
    own=[r['target_answer'] for r in rows],mixed=[r['mixed'] for r in rows],edited=[r['edited_mixed'] for r in rows])
 devs=cols(dv); dscore={}
 for kind in ['demo','rows']:
  dscore[kind]=correct(measure(dv,kind,'target',devs['target']),devs['own'])+correct(measure(dv,kind,'target',devs['donor']),devs['mixed'])
 kind=max(dscore,key=dscore.get); c=cols(ts); out={}
 def add(name,graph,key,expect,emb=None):
  out[name]=(measure(ts,kind,graph,c[key],emb),c[expect])
 add("text_original","target","target","own")
 add("text_swap","target","donor","mixed")
 add("text_edited","edited","donor","edited")
 # The checkpoint state is explicitly supplied to the donor, then recovered from
 # its contextual activations. It is NOT inferred from two graph hops.
 train_ids=torch.tensor([labels.index(r["target_state"]) for r in tr]+[labels.index(r["donor_state"]) for r in tr])
 Y=torch.nn.functional.one_hot(train_ids,8).float()
 meta=[]
 for t,model,tag in [(tok,q,'qwen'),(st,s,'smol')]:
  X=torch.cat([source_rows(t,model,tr,'target'),source_rows(t,model,tr,'donor')])
  mu,sd,ym,W=ridges(X,Y,8.0)
  def translated(kind):
   h=source_rows(t,model,ts,kind)
   a=((h-mu)/sd)@W+ym
   p=(a*4.).softmax(-1)
   return p,(p.to(dev,dt)@lex)
  p_a,e_a=translated('target');p_b,e_b=translated('donor');p_s,e_s=translated('sham')
  meta.append(dict(sender=tag,donor_decode=correct(p_b.tolist(),c["donor"]),train_rows=len(Y),wire_fp16_bytes=16,
      sample_weights=p_b[0].tolist()))
  add(tag+"_original","target","target","own",e_a)
  # All injected tensor paths have dummy text IDs at the replaced slot, identical in every condition.
  add(tag+"_swap","target","target","mixed",e_b)
  add(tag+"_edited","edited","target","edited",e_b)
  add(tag+"_sham","target","target","own",e_s)
  # Rotate the named lexicon intentionally. The equal size payload carries a different node identity.
  p_bad=p_b.roll(1,-1);bad=p_bad.to(dev,dt)@lex
  add(tag+"_permuted","target","target","mixed",bad)
  if tag=="qwen":
   hh=source_rows(tok,q,ts,'donor').to(dev,dt);norm=lex.float().square().mean().sqrt()
   hh=(hh.float()/hh.float().square().mean(-1,keepdim=True).sqrt()*norm).to(dt)
   add("qwen_untranslated_swap","target","target","mixed",hh)
 # Hard embedding equality, no adapter: tensor injection is identical to the text control.
 add("exact_embedding_swap","target","target","mixed",lex[[labels.index(x) for x in c['donor']]])
 if max(abs(x-y) for a,b in zip(out['exact_embedding_swap'][0],out['text_swap'][0]) for x,y in zip(a,b))>2e-3:raise RuntimeError('unmatched text and embedding readout')
 summary={k:correct(p,y) for k,(p,y) in out.items()}
 print(json.dumps({"dev":dscore,"selected":kind,"summary":summary,"lexicon":meta},indent=2),flush=True)
 receipt=dict(scope="supervised checkpoint transport; no autonomous route derivation",n=len(ts),device=str(dev),
     scenario=dict(train=10011,dev=10112,test=10213),template=kind,dev_correct_of_48=dscore,pass_gate=dict(text_min_per_lane=48,
     passed=all(summary[m]>=48 for m in ('text_original','text_swap','text_edited'))),
     options=list(labels),metrics=summary,lexicon=meta,examples=ts,
     scores={k:p for k,(p,y) in out.items()},expected={k:y for k,(p,y) in out.items()},
     run_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_s=time.perf_counter()-begin)
 temp=root/'results.tmp';temp.write_text(json.dumps(receipt,indent=2));temp.replace(root/'results.json')
if __name__=='__main__': main()
