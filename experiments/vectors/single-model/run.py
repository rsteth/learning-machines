"""Frozen Qwen, answer-only synthetic routing, four matched scratch positions."""
import json,sys,random,time,hashlib
from pathlib import Path
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from run import load,seconds,pick_ci
labels="ABCDEFGH"
@torch.inference_mode()
def main():
 torch.set_num_threads(4); torch.manual_seed(286)
 dev=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
 dtype=torch.float16 if dev.type=="mps" else torch.float32
 tok,q=load("receiver",dev,dtype); e=q.get_input_embeddings()
 emb_rms=e.weight.float().square().mean().sqrt().item()
 rng=random.Random(92741); rows=[]
 for hops in (2,3,4):
  for i in range(16):
   path=list(labels);rng.shuffle(path); cycle=dict(zip(path,path[1:]+path[:1])); start=path[0]
   facts=list(cycle.items());rng.shuffle(facts)
   goal=path[hops]
   examples="Rules: Each line gives the next node. One move follows one arrow. Return the final node.\n"
   prompt=examples+"\n".join(a+" -> "+b for a,b in facts)+f"\nStart at {start}. Make exactly {hops} moves.\nWorking memory:"
   rows.append(dict(prompt=prompt,gold=goal,hops=hops,path=path[:hops+1],mode_results={}))
 def enc(s): return tok.encode(s,add_special_tokens=False)
 tail=enc("\nFinal node:")
 options=[enc(" "+x) for x in labels]
 assert all(len(t)==1 for t in options); candidate=torch.tensor([t[0] for t in options],device=dev)
 filler=torch.tensor(enc(" ."),device=dev);assert filler.numel()==1
 modes={"direct":0,"filler4":4,"text4":4,"latent4":4,"noise4":4}
 times={m:[] for m in modes}
 for j in range(0,len(rows),8):
  batch=rows[j:j+8]; ids=[enc(r["prompt"]) for r in batch]
  assert len(set(map(len,ids)))==1,"unexpected position mismatch"
  x=torch.tensor(ids,device=dev); n=len(batch); suffix=torch.tensor(tail,device=dev)[None].expand(n,-1)
  for m,steps in modes.items():
   begin=time.perf_counter()
   pre=q.model(input_ids=x,use_cache=True); c=pre.past_key_values; h=pre.last_hidden_state[:,-1:]; b0=c.get_seq_length()
   words=[[] for _ in batch]; trace=[[] for _ in batch]
   for t in range(steps):
    if m=="text4":
     nt=q.lm_head(h).argmax(-1); z=q.model(input_ids=nt,past_key_values=c,use_cache=True)
     for k,v in enumerate(nt.view(-1).tolist()): words[k].append(v)
    elif m=="filler4":
     z=q.model(input_ids=filler[None,:].expand(n,-1),past_key_values=c,use_cache=True)
    else:
     f=h.float() if m=="latent4" else torch.randn(tuple(h.shape),generator=torch.Generator().manual_seed(j*11+t+114)).to(dev)
     v=(f/f.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-8)*emb_rms).to(dtype)
     assert torch.isfinite(v).all()
     for k,val in enumerate(h.float().square().mean(-1).sqrt().view(-1).tolist()): trace[k].append(val)
     z=q.model(inputs_embeds=v,past_key_values=c,use_cache=True)
    h,c=z.last_hidden_state[:,-1:],z.past_key_values
   assert c.get_seq_length()==b0+steps
   out=q.model(input_ids=suffix,past_key_values=c,use_cache=True).last_hidden_state[:,-1,:]
   score=q.lm_head(out).float().index_select(1,candidate)
   chosen=score.argmax(-1).tolist(); margins=(score.max(-1).values-score.topk(2).values[:,-1]).tolist()
   times[m].append(seconds(begin,dev))
   for k,r in enumerate(batch):
    r["mode_results"][m]=dict(pred=labels[chosen[k]],margin=margins[k],generated_text=tok.decode(words[k],skip_special_tokens=False),
        activation_rms=trace[k],generated_token_count=len(words[k]),extra_positions=steps)
 gains={}
 for m in modes:
  ok=[r["mode_results"][m]["pred"]==r["gold"] for r in rows]
  gains[m]=dict(correct=sum(ok),n=len(rows),ci95=pick_ci(ok,16),mean_batch_ms=1000*sum(times[m])/len(times[m]),
     by_hop={i:sum(r["mode_results"][m]["pred"]==r["gold"] for r in rows if r["hops"]==i) for i in (2,3,4)})
 for r in rows:
  assert all(r["mode_results"][m]["generated_token_count"]==(4 if m=="text4" else 0) for m in modes)
 a={"device":str(dev),"dtype":str(dtype),"n":len(rows),"seed":92741,"qwen_revision":"989aa7980e4cf806f80c7fef2b1adb7bc71aa306","source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"task":"synthetic directed-cycle following; eight candidates","calibration":"no weights fitted; feedback matched to embedding RMS","metrics":gains,"cases":rows}
 dst=here/"result.json";tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(a,indent=2));tmp.replace(dst)
 print(json.dumps(gains),flush=True)
if __name__=="__main__": main()
