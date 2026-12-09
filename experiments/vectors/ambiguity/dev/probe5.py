import sys
sys.path.insert(0,'ambiguity')
import fork
lab=fork.Lab()
for kind in fork.TEMPLATES:
    maps,r=fork.stage_a(lab,kind,fork.SEEDS['dev_a'],fork.N['dev'],soft=False)
    g=fork.gate_a(r); print(kind,'GATE min',round(min(g.values()),2),'sum',round(sum(g.values()),2),{k:round(v,2) for k,v in g.items()})
    print('   membership',{c:(r[c]['membership']['correct'],r[c]['membership']['n']) for c in fork.CELLS},{c:r[c]['lookup_top_probability'] for c in fork.CELLS})
    b=fork.stage_b(lab,kind,fork.SEEDS['dev_b'],fork.N['dev'])
    for who,v in b['senders'].items():
        print('  sender',who,'lanes',{l:(s['correct'],s['when_sender_top1_not_valid']) for l,s in v['lanes'].items()})
