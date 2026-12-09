"""Same cases, same scores, native receiver states before the transfer fit."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
from run import load,pool,rotate,hid,ids,seconds,pick_ci
P=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
    source=P/'mbpp-stripped.json'; raw=source.read_bytes(); d=json.loads(raw)
    torch.set_num_threads(4); k=d['settings']['slots']
    device=torch.device(d['device']);dt=torch.float16 if device.type=='mps' else torch.float32
    tok,q=load('receiver',device,dt)
    H=q.config.num_key_value_heads; V=q.config.hidden_size//q.config.num_attention_heads
    vectors={}
    start=time.perf_counter()
    for e in d['examples']:
        _,layers=hid(q,tok,e['selected_source'],k,device)
        row=[]
        for layer,states in zip(q.model.layers,layers):
            l=layer.input_layernorm(states)
            row.append(pool(torch.cat([layer.self_attn.k_proj(l),layer.self_attn.v_proj(l)],-1),k)[0])
        vectors[e['id']]=row
    encode_s=seconds(start,device)
    cue=ids(tok,'\nTask: ')
    start=time.perf_counter()
    for e in d['examples']:
        c=DynamicCache(config=q.config); pos=torch.arange(k,device=device).reshape(1,k)
        for i in range(q.config.num_hidden_layers):
            kv=torch.stack([vectors[id][i] for id in e['candidates']]); ks,vs=kv.split(H*V,dim=-1)
            ks=ks.reshape(-1,k,H,V).transpose(1,2);vs=vs.reshape(-1,k,H,V).transpose(1,2)
            cos,sin=q.model.rotary_emb(ks,pos);c.update(ks*cos[:,None]+rotate(ks)*sin[:,None],vs,i)
        y=ids(tok,e['query']); x=torch.tensor(cue+y,device=device)[None].expand(len(e['candidates']),-1).contiguous()
        mask=torch.ones((x.shape[0],x.shape[1]+k),device=device,dtype=torch.long)
        out=q.model(input_ids=x,attention_mask=mask,past_key_values=c,use_cache=False).last_hidden_state
        logits=q.lm_head(out[:,-len(y)-1:-1]).float()
        row=-torch.log_softmax(logits,-1).gather(-1,torch.tensor(y,device=device)[None,:,None].expand(x.shape[0],-1,-1)).squeeze(-1).mean(-1)
        if not torch.isfinite(row).all(): raise RuntimeError('nonfinite')
        row=row.cpu().tolist()
        rank=sorted(range(len(row)),key=lambda i:(row[i],i)).index(e['gold'])+1
        e['scores']['self_kv']=row;e['ranks']['self_kv']=rank
    ranks=[e['ranks']['self_kv'] for e in d['examples']]; n=len(ranks)
    report=dict(baseline_sha256=hashlib.sha256(raw).hexdigest(),encode_s=encode_s,score_s=seconds(start,device),
        note="Qwen reads candidate directly to obtain K/V; not a communication result. Same eight slots, task, decoder and candidates.",
        hits=ranks.count(1),n=n,MRR=sum(1/r for r in ranks)/n,CI95=pick_ci([r==1 for r in ranks],87),
        rows=[dict(id=e['id'],scores=e['scores']['self_kv'],rank=e['ranks']['self_kv']) for e in d['examples']])
    target=P/'self-cache-diagnostic.json'
    target.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
if __name__=='__main__': main()
