import sys, random, torch
sys.path.insert(0,'ambiguity')
import fork
lab=fork.Lab()
heads={
 'short':('Is the key in the dictionary? Answer yes or no.\nDictionary: {"J":"U","K":"R"}\nKey: K\nAnswer: yes\n\nDictionary: {"J":"U","K":"R"}\nKey: M\nAnswer: no\n\n'),
 'shots':('Is the key in the dictionary? Answer yes or no.\n'
   'Dictionary: {"J":"U","K":"R","M":"T","P":"Q","S":"L","W":"N"}\nKey: P\nAnswer: yes\n\n'
   'Dictionary: {"T":"M","L":"Z","Q":"J","R":"W","N":"K","U":"P"}\nKey: S\nAnswer: no\n\n'
   'Dictionary: {"P":"K","Z":"S","J":"N","M":"U","W":"T","L":"R"}\nKey: K\nAnswer: no\n\n'
   'Dictionary: {"R":"Q","K":"Z","U":"L","N":"M","S":"W","T":"J"}\nKey: N\nAnswer: yes\n\n'),
 'keys':('List the keys of the dictionary, then say whether the key is one of them. Answer yes or no.\n'
   'Dictionary: {"J":"U","K":"R","M":"T","P":"Q","S":"L","W":"N"}\nKeys: J K M P S W\nKey: P\nAnswer: yes\n\n'
   'Dictionary: {"T":"M","L":"Z","Q":"J","R":"W","N":"K","U":"P"}\nKeys: T L Q R N U\nKey: S\nAnswer: no\n\n'
   'Dictionary: {"P":"K","Z":"S","J":"N","M":"U","W":"T","L":"R"}\nKeys: P Z J M W L\nKey: K\nAnswer: no\n\n'),
}
yn=torch.tensor([lab.qt.encode(' yes',add_special_tokens=False)[0],lab.qt.encode(' no',add_special_tokens=False)[0]],device=lab.dev)
print('yes/no token lens',len(lab.qt.encode(' yes',add_special_tokens=False)),len(lab.qt.encode(' no',add_special_tokens=False)))
rng=random.Random(fork.SEEDS['dev_a']); maps={c:[fork.receiver_map(rng,c) for _ in range(24)] for c in fork.CELLS}
@torch.inference_mode()
def member(head,edges,node,keys=False):
    extra=("Keys: "+" ".join(k for k,_ in edges)+"\n") if keys else ""
    x=torch.tensor([lab.qt.encode(head+"Dictionary: "+fork.as_json(edges)+"\n"+extra+"Key: "+node+"\nAnswer:",add_special_tokens=False)],device=lab.dev)
    h=lab.q.model(input_ids=x,use_cache=False).last_hidden_state[:,-1]
    l=lab.q.lm_head(h).float().index_select(1,yn)[0]
    return bool(l[0]>l[1]), float(l[0]-l[1])
for name,head in heads.items():
    tp=tn=p=n=0; margins={True:[],False:[]}
    for c,mm in maps.items():
        for m in mm:
            for node in (m['x'],m['y']):
                truth=node in dict(m['edges']); got,mg=member(head,m['edges'],node,keys=(name=='keys'))
                margins[truth].append(mg)
                if truth: p+=1; tp+=got
                else: n+=1; tn+=not got
    import statistics as st
    print(name,'present said yes',tp,'/',p,' missing said no',tn,'/',n,' margin medians present/missing',round(st.median(margins[True]),2),round(st.median(margins[False]),2))
    # best threshold on margin
    best=max(((sum(m>t for m in margins[True])+sum(m<=t for m in margins[False]))/(p+n),t) for t in sorted(margins[True]+margins[False]))
    print('   best single threshold acc',round(best[0],3),'at',round(best[1],2))
