import sys, json, random
sys.path.insert(0,'ambiguity')
import fork
lab=fork.Lab()
for kind in ['rule','plain']:
    maps,r=fork.stage_a(lab,kind,fork.SEEDS['dev_a'],fork.N['dev'],soft=True)
    print(kind,'TEXT',{k:round(v,2) for k,v in fork.gate_a(r).items()})
    for c in fork.CELLS:
        print('  ',c,'floor x/y',r[c]['floor']['answers_x'],r[c]['floor']['answers_y'],
              'soft answers_x by w',{w:v['answers_x'] for w,v in r[c]['soft'].items()},
              'answers_y',{w:v['answers_y'] for w,v in r[c]['soft'].items()},
              'rolled correct',{w:v['correct'] for w,v in r[c]['soft_rolled'].items() if w in('0.25','0.5','0.9')})
    b=fork.stage_b(lab,kind,fork.SEEDS['dev_b'],fork.N['dev'])
    for who,v in b['senders'].items():
        print('  sender',who,{k:(round(x,3) if isinstance(x,float) else x) for k,x in v.items() if k not in('packets','lanes','runner_up_weights')})
        print('     runner-up weights',[round(x,3) for x in sorted(v['runner_up_weights'])])
        print('     lanes',{l:(s['correct'],s['when_sender_top1_valid'],s['when_sender_top1_not_valid']) for l,s in v['lanes'].items()})
