"""Synthetic cyclic world: prediction, representation and composition. CPU only."""
import argparse, csv, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.stats import spearmanr

torch.set_num_threads(1)

class FreeModel(nn.Module):
    def __init__(self,n):
        super().__init__(); self.embedding=nn.Embedding(n,2)
        self.head=nn.Sequential(nn.Linear(3,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,n))
    def forward(self,s,a):
        return self.head(torch.cat([self.embedding(s),a[:,None].float()/7],dim=1))
    def coordinates(self): return self.embedding.weight

class RotationModel(nn.Module):
    def __init__(self,n):
        super().__init__(); self.phase=nn.Parameter(torch.rand(n)*2*math.pi)
        self.angle=nn.Parameter(torch.rand(())*2*math.pi-math.pi)
        self.log_scale=nn.Parameter(torch.tensor(3.0))
    def coordinates(self): return torch.stack([self.phase.cos(),self.phase.sin()],dim=1)
    def forward(self,s,a):
        phase=self.phase[s]+a*self.angle
        x=torch.stack([phase.cos(),phase.sin()],dim=1)
        return self.log_scale.exp().clamp(max=250)*(x@self.coordinates().T)

def world(n,seed):
    rng=np.random.default_rng(seed); perm=rng.permutation(n); pos=np.argsort(perm)
    steps=np.array([-7,-5,-3,-2,-1,1,2,3,5,7]); long=np.array([-12,-11,-10,-9,-8,8,9,10,11,12])
    def make(actions):
        s,a=np.meshgrid(np.arange(n),actions,indexing='ij'); s=s.ravel(); a=a.ravel()
        y=perm[(pos[s]+a)%n]; return np.stack([s,a,y],axis=1)
    allp=make(steps); train=[]; test=[]
    for s in range(n):
        ix=rng.permutation(len(steps))+s*len(steps); train.extend(ix[:7]); test.extend(ix[7:])
    return tuple(torch.tensor(x,dtype=torch.long) for x in (allp[train],allp[test],make(long))),pos

def distribution_loss(logits,y,noise):
    logp=logits.log_softmax(dim=-1)
    return -(1-noise)*logp[torch.arange(len(y)),y].mean()-noise*logp.mean()

def geo(coords,pos):
    z=coords.detach().numpy().astype(float); z-=z.mean(0); n=len(z)
    true=np.stack([np.cos(2*np.pi*pos/n),np.sin(2*np.pi*pos/n)],axis=1)
    z/=max(np.linalg.norm(z),1e-12); true/=np.linalg.norm(true)
    u,_,vt=np.linalg.svd(z.T@true); aligned=z@u@vt
    ix=np.triu_indices(n,1); dz=np.linalg.norm(z[:,None]-z[None,:],axis=-1)[ix]; dt=np.linalg.norm(true[:,None]-true[None,:],axis=-1)[ix]
    # Quantize to remove numerical tie breaking in the reference distances.
    return float(np.linalg.norm(aligned-true)),float(spearmanr(dz,np.round(dt,12)).statistic)

def evaluate(model,splits,pos,noise,seed,epoch,name):
    row={'seed':seed,'model':name,'epoch':epoch}
    with torch.no_grad():
        for label,data in zip(['train','heldout','long'],splits):
            s,a,y=data.T; logits=model(s,a)
            row[label+'_bits']=float(distribution_loss(logits,y,noise)/math.log(2))
            row[label+'_acc']=float((logits.argmax(-1)==y).float().mean())
        n=len(pos); perm=np.argsort(pos); steps=torch.tensor([-7,-5,-3,-2,-1,1,2,3,5,7]); s,a,b=torch.cartesian_prod(torch.arange(n),steps,steps).T
        first=model(s,a).argmax(-1); end=model(first,b).argmax(-1); target=torch.tensor(perm[(pos[s.numpy()]+a.numpy()+b.numpy())%n]); row['compose_acc']=float((end==target).float().mean())
        row['shape_error'],row['distance_rho']=geo(model.coordinates(),pos)
        if name=='rotation':
            phase=model.phase.detach().numpy(); n=len(pos)
            scores=np.abs(np.exp(1j*(phase[None,:]-2*np.pi*np.arange(n)[:,None]*pos[None,:]/n)).mean(axis=1))
            k=int(scores.argmax()); row['winding']=k; row['winding_coherence']=float(scores[k]); row['learned_step_turns']=float(model.angle.detach())/(2*np.pi)
    return row

def lookup(splits,noise,seed,n):
    train=splits[0]; table={(int(s),int(a)):int(y) for s,a,y in train}; row={'seed':seed,'model':'lookup','epoch':0,'shape_error':'','distance_rho':'','compose_acc':''}
    for label,data in zip(['train','heldout','long'],splits):
        logits=torch.zeros(len(data),n)
        for i,(s,a,y) in enumerate(data.tolist()):
            if (s,a) in table:
                logits[i,table[s,a]]=math.log(((1-noise)+noise/n)/(noise/n)) if noise else 30
        row[label+'_bits']=float(distribution_loss(logits,data[:,2],noise)/math.log(2)); row[label+'_acc']=float((logits.argmax(-1)==data[:,2]).float().mean())
    return row

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=5); p.add_argument('--epochs',type=int,default=1000); p.add_argument('--states',type=int,default=32); p.add_argument('--noise',type=float,default=.05); p.add_argument('--out',type=Path,default=Path('results.csv')); args=p.parse_args(); rows=[]
    if args.states<29 or not 0<=args.noise<1: p.error('states must be >=29 and noise in [0,1)')
    checkpoints={0,10,30,100,300,args.epochs}
    for seed in range(args.seeds):
        splits,pos=world(args.states,seed); rows.append(lookup(splits,args.noise,seed,args.states))
        for name,cls in [('free',FreeModel),('rotation',RotationModel)]:
            torch.manual_seed(seed); model=cls(args.states); opt=torch.optim.Adam(model.parameters(),lr=.025 if name=='rotation' else .01)
            s,a,y=splits[0].T
            for ep in range(args.epochs+1):
                if ep in checkpoints: rows.append(evaluate(model,splits,pos,args.noise,seed,ep,name))
                if ep==args.epochs: break
                opt.zero_grad(); loss=distribution_loss(model(s,a),y,args.noise); loss.backward(); opt.step()
    fields=['seed','model','epoch','train_bits','train_acc','heldout_bits','heldout_acc','long_bits','long_acc','compose_acc','shape_error','distance_rho','winding','winding_coherence','learned_step_turns']
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r['epoch']==args.epochs or r['model']=='lookup': print(r)
if __name__=='__main__': main()
