"""Verify answer readout with the actual solution trace supplied (not reasoning)."""
import json,sys,hashlib
from pathlib import Path
import torch
sub=Path(__file__).resolve().parent;sys.path.insert(0,str(sub.parent))
from run import load
raw=(sub/"result.json").read_bytes(); data=json.loads(raw)
p=(sub/"run.py").read_bytes()
assert hashlib.sha256(p).hexdigest()==data["source_sha256"]
D=torch.device(data["device"]); dtype=torch.float16 if D.type=="mps" else torch.float32
with torch.inference_mode():
 torch.set_num_threads(4);tok,q=load("receiver",D,dtype)
 labels="ABCDEFGH"; enc=lambda s:tok.encode(s,add_special_tokens=False)
 lid=torch.tensor([enc(" "+c)[0] for c in labels],device=D)
 result={}
 for name,none in [("supplied_trace",False),("supplied_endpoint",True)]:
  pred=[]
  for j in range(0,48,8):
   rr=data["cases"][j:j+8]
   prompts=[r["prompt"]+" "+("Independent answer: "+r["gold"] if none else " -> ".join(r["path"]))+"\nFinal node:" for r in rr]
   x=[enc(p) for p in prompts];assert len(set(map(len,x)))==1
   out=q.model(input_ids=torch.tensor(x,device=D),use_cache=False).last_hidden_state[:,-1]
   pred += [labels[i] for i in q.lm_head(out).index_select(1,lid).argmax(1).tolist()]
  result[name]=sum(a==b["gold"] for a,b in zip(pred,data["cases"]))
result.update(n=48,baseline_sha256=hashlib.sha256(raw).hexdigest())
(sub/"readout-check.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result))
