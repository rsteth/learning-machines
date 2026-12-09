"""Frozen cross-family layerwise pre-RoPE KV ridge pilot. All code is inert data."""
import argparse, ast, hashlib, json, os, random, re, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
ROOT=Path(__file__).resolve().parent
SPECS=['HuggingFaceTB/SmolLM2-360M-Instruct@a10cc1512eabd3dde888204e902eca88bddb4951','Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306']
METHODS=['empty','lexical','english','vector','hybrid','shuffled_vector','english_shuffled_vectors','raw']
def pool(x,k):
    n=x.shape[1]
    if n<k: raise ValueError(f"expected at least {k} tokens, got {n}")
    return torch.stack([x[:,i*n//k:(i+1)*n//k].mean(1) for i in range(k)],1)
def strip(code):
    t=ast.parse(code); names={}
    for n in ast.walk(t):
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)): names.setdefault(n.name,'f'+str(len(names)))
        if isinstance(n,ast.arg) or (isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)):
            key=n.arg if isinstance(n,ast.arg) else n.id
            names.setdefault(key,'v'+str(len(names)))
    for n in ast.walk(t):
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)): n.name=names[n.name]
        if isinstance(n,ast.arg): n.arg=names[n.arg]
        if isinstance(n,ast.Name): n.id=names.get(n.id,n.id)
        if hasattr(n,'body') and isinstance(n.body,list):
            n.body=[v for v in n.body if not(isinstance(v,ast.Expr) and isinstance(v.value,ast.Constant) and isinstance(v.value.value,str))]
            if not n.body:n.body=[ast.Pass()]
    return ast.unparse(ast.fix_missing_locations(t))
def calibration(n,seed):
    """Synthetic non-MBPP texts and code; no task prompts, labels or snippets."""
    rng=random.Random(seed)
    subjects='astronomy pottery theater music glaciers birds ferries lichens elevators textiles tide pools optics'.split()
    ops=['+', '-', '*', '//', '%']
    for i in range(n):
        a,b,c=(rng.randrange(2,900) for _ in range(3)); words=rng.sample(subjects,4)
        op=rng.choice(ops); x,y,z=rng.sample('cargo signal length scale parcel vector dial margin'.split(),3)
        if i%2: yield f"def {x}({y}, {z}):\n    out = []\n    for k in range({a%19+2}):\n        if k % {b%7+2} != 0:\n            out.append(({y} {op} {z}) + k + {c})\n    return out"
        else: yield f"In a report on {words[0]} and {words[1]}, page {a} summarizes {words[2]} while chapter {b} compares it with {words[3]}. The author found {c} records, noted several errors in measurement, and asked the team to revisit the finding."
def rotate(x): return torch.cat((-x[...,x.shape[-1]//2:],x[...,:x.shape[-1]//2]),-1)
def seconds(t,device):
    if device.type=='mps': torch.mps.synchronize()
    return time.perf_counter()-t
def pick_ci(arr, seed):
    rng=np.random.default_rng(seed); n=len(arr); a=np.asarray(arr,dtype=float)
    return [float(x) for x in np.quantile(a[rng.integers(n,size=(3000,n))].mean(1),[.025,.975])]
def load(tag,dev,dtype):
    path=ROOT/'models'/tag
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(path,dtype=dtype,local_files_only=True,
            use_safetensors=True,trust_remote_code=False,attn_implementation='sdpa').to(dev).eval()
    model.requires_grad_(False)
    return tok,model
def ids(tok,s): return tok.encode(s,add_special_tokens=False)
def hid(model,tok,text,k,dev):
    z=tok(text,return_tensors='pt',add_special_tokens=False,truncation=True,max_length=256).input_ids.to(dev)
    h=model.model(input_ids=z,use_cache=False,output_hidden_states=True).hidden_states
    return z,h
def ridges(x,y,lam=1.0):
    # standardized features, dual solve for small N, intercept not regularized
    mu=x.mean(0); scale=x.std(0).clamp_min(.01); ym=y.mean(0); x=(x-mu)/scale; y=y-ym
    if len(x)<x.shape[1]:
        g=x@x.T; g.diagonal().add_(lam); w=x.T@torch.linalg.solve(g,y)
    else:
        g=x.T@x; g.diagonal().add_(lam); w=torch.linalg.solve(g,x.T@y)
    return mu,scale,ym,w
@torch.inference_mode()
def main(a):
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev=torch.device(a.device if a.device!='auto' else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    dt=torch.float16 if dev.type=='mps' else torch.float32
    print('device',dev,'dtype',dt,flush=True)
    st,s=load('sender',dev,dt); qt,q=load('receiver',dev,dt)
    k=a.slots; nc=q.config.num_hidden_layers; ds=s.config.num_hidden_layers
    heads=q.config.num_key_value_heads; hd=q.config.hidden_size//q.config.num_attention_heads
    match=[round(i*(ds-1)/(nc-1)) for i in range(nc)]
    def sx(text):
        _,ss=hid(s,st,text,k,dev)
        return [pool(ss[j],k)[0].float().cpu() for j in match]
    t=time.perf_counter(); X=[[] for _ in range(nc)]; Y=[[] for _ in range(nc)]
    for text in calibration(a.cal,a.seed+1):
        xx=sx(text);_,qq=hid(q,qt,text,k,dev)
        for i,l in enumerate(q.model.layers):
            h=l.input_layernorm(qq[i]); target=torch.cat([l.self_attn.k_proj(h),l.self_attn.v_proj(h)],-1)
            X[i].append(xx[i]);Y[i].append(pool(target,k)[0].float().cpu())
    maps=[ridges(torch.cat(x),torch.cat(y)) for x,y in zip(X,Y)]
    cal_time=seconds(t,dev); print('bridge fit seconds',round(cal_time,2),flush=True)
    def predicted(text):
        vals=[]
        for x,(mu,sd,ym,w) in zip(sx(text),maps): vals.append((((x-mu)/sd)@w+ym).to(dev,dt))
        return vals
    def english(code):
        p=st.apply_chat_template([{'role':'user','content':"Describe what the Python function does in one short English sentence. Do not copy code or names.\n"+code}],tokenize=False,add_generation_prompt=True)
        inp=st(p,return_tensors='pt',add_special_tokens=False,truncation=True,max_length=384).input_ids.to(dev)
        out=s.generate(inp,attention_mask=torch.ones_like(inp),do_sample=False,max_new_tokens=a.english_tokens,pad_token_id=st.eos_token_id)
        return st.decode(out[0,inp.shape[1]:],skip_special_tokens=True).strip()
    def cache(vectors):
        if vectors is None:return None
        c=DynamicCache(config=q.config)
        pos=torch.arange(k,device=dev).reshape(1,k)
        for i in range(nc):
            v=torch.stack([x[i] for x in vectors]); kp,vp=v.split(heads*hd,dim=-1)
            kp=kp.reshape(-1,k,heads,hd).transpose(1,2)
            vp=vp.reshape(-1,k,heads,hd).transpose(1,2)
            cos,sin=q.model.rotary_emb(kp,pos)
            c.update(kp*cos[:,None]+rotate(kp)*sin[:,None],vp,i)
        if c.get_seq_length()!=k: raise RuntimeError('wrong cache length')
        return c
    cue=ids(qt,'\nTask: ')
    def score(query,prefixes,vectors=None):
        targ=ids(qt,query)
        buf=[ids(qt,p)[:256]+cue+targ for p in prefixes]; n=max(map(len,buf))
        x=torch.zeros((len(buf),n),device=dev,dtype=torch.long)
        att=torch.zeros((len(buf),n+(0 if vectors is None else k)),device=dev,dtype=torch.long)
        ks=0 if vectors is None else k
        for i,row in enumerate(buf):
            x[i,:len(row)]=torch.tensor(row,device=dev);att[i,:ks+len(row)]=1
        result=q.model(input_ids=x,attention_mask=att,past_key_values=cache(vectors),use_cache=False)
        last=len(targ)
        qh=torch.stack([result.last_hidden_state[i,len(row)-last-1:len(row)-1] for i,row in enumerate(buf)])
        logits=q.lm_head(qh).float()
        nll=-torch.log_softmax(logits,-1).gather(-1,torch.tensor(targ,device=dev)[None,:,None].expand(len(buf),-1,-1)).mean(1)
        if not torch.isfinite(nll).all():raise RuntimeError('nonfinite scorer')
        return nll.reshape(-1).cpu().tolist()
    original=json.loads((ROOT/'mbpp.json').read_text()); usable=[]
    for r in original:
        try:
            code=strip(r['code']) if a.variant=='stripped' else r['code']
            if not (k<=len(ids(st,code))<=256 and len(r['prompt'])>=20):continue
            usable.append((r['task_id'],r['prompt'],code))
        except (SyntaxError,ValueError):continue
    rng=random.Random(a.seed); chosen=rng.sample(usable,a.n); n=len(chosen)
    text=[]; v=[]; encode={'english':0.,'vector':0.}
    for tid,p,code in chosen:
        t=time.perf_counter(); text.append(english(code)); encode['english']+=seconds(t,dev)
        t=time.perf_counter(); v.append(predicted(code)); encode['vector']+=seconds(t,dev)
        print('encoded',tid,flush=True)
    # position-stable cyclic derangement; never align the wrong-cache control by chance.
    results=[]; lat={m:[] for m in METHODS}
    for j,(tid,p,code) in enumerate(chosen):
        cs=[j,*rng.sample([i for i in range(n) if i!=j],a.choices-1)];rng.shuffle(cs)
        jitter=list(range(len(cs))); rng.shuffle(jitter)
        for ii in range(len(cs)): 
            if jitter[ii]==ii:
                jj=(ii+1)%len(cs);jitter[ii],jitter[jj]=jitter[jj],jitter[ii]
        assert all(ii!=jj for ii,jj in enumerate(jitter))
        vp=[v[i] for i in cs]; wrong=[v[cs[i]] for i in jitter]; en=[text[i] for i in cs]
        toks=lambda s:set(re.findall(r'[a-z]+',s.lower()))
        target=toks(p)
        values={}
        for m in METHODS:
            tm=time.perf_counter()
            if m=='empty': row=score(p,[''])
            elif m=='lexical': row=[-len(target&toks(chosen[i][2])) for i in cs]
            elif m=='english': row=score(p,en)
            elif m=='vector': row=score(p,['']*len(cs),vp)
            elif m=='hybrid': row=score(p,en,vp)
            elif m=='shuffled_vector': row=score(p,['']*len(cs),wrong)
            elif m=='english_shuffled_vectors': row=score(p,en,wrong)
            else: row=score(p,[chosen[i][2] for i in cs])
            lat[m].append(seconds(tm,dev)); values[m]=row*len(cs) if m=='empty' else row
        gold=cs.index(j)
        ranks={m:sorted(range(len(cs)),key=lambda i:(values[m][i],i)).index(gold)+1 for m in METHODS}
        results.append(dict(id=tid,query=p,candidates=[chosen[i][0] for i in cs],english=en,gold=gold,
            scores=values,ranks=ranks,selected_source=code,
            slots_by_layer=torch.stack([z.float().square().mean(-1).sqrt().cpu() for z in v[j]]).tolist()))
        print('scored',tid,ranks,flush=True)
    metrics={}
    for m in METHODS:
        ok=[r['ranks'][m]==1 for r in results]
        metrics[m]={'hits':sum(ok),'n':n,'accuracy':sum(ok)/n,'CI95':pick_ci(ok,a.seed),
            'median_scoring_ms':round(1000*float(np.median(lat[m])),2),'mean_reciprocal_rank':sum(1/r['ranks'][m] for r in results)/n}
    deltas={m:pick_ci([int(r['ranks'][m]==1)-int(r['ranks']['english']==1) for r in results],a.seed) for m in ['vector','hybrid']}
    payload={'protocol':'two-model layerwise pre-RoPE KV ridge transfer (adaptation, not exact upstream reproduction)',
      'model_revisions':SPECS,'benchmark_revision':(ROOT/'mbpp.revision').read_text().strip(),
      'benchmark_sha256':hashlib.sha256((ROOT/'mbpp.json').read_bytes()).hexdigest(),'torch':torch.__version__,
      'settings':vars(a),'device':str(dev),'dtype':str(dt),'calibration_s':cal_time,'matched_sender_layers':match,
      'wire_vector_bytes_per_candidate':nc*2*k*heads*hd*torch.empty((),dtype=dt).element_size(),
      'wire_text_mean_utf8_bytes':sum(len(x.encode()) for x in text)/n,
      'mean_sender_ms':{m:1000*t/n for m,t in encode.items()},'chance':1/a.choices,
      'stats':metrics,'paired_delta_CI_vs_english':deltas,'examples':results}
    out=ROOT/a.out; tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2)); tmp.replace(out)
    print(json.dumps({m:v['hits'] for m,v in metrics.items()}),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=24);ap.add_argument('--choices',type=int,default=8)
    ap.add_argument('--cal',type=int,default=96);ap.add_argument('--slots',type=int,default=8);ap.add_argument('--seed',type=int,default=41)
    ap.add_argument('--english-tokens',type=int,default=40);ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--device',choices=['auto','mps','cpu'],default='auto');ap.add_argument('--out',default='pilot.json')
    ap.add_argument('--variant',choices=['stripped','standard'],default='stripped')
    args=ap.parse_args();assert 2<=args.choices<=args.n and args.cal>=4 and 2<=args.slots<=64
    main(args)
