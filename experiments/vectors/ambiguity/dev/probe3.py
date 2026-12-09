import sys
sys.path.insert(0,'ambiguity')
import fork
lab=fork.Lab()
for kind in fork.TEMPLATES:
    maps,r=fork.stage_a(lab,kind,fork.SEEDS['dev_a'],fork.N['dev'],soft=True)
    g=fork.gate_a(r); print(kind,'GATE min',round(min(g.values()),2),{k:round(v,2) for k,v in g.items()})
    for c in fork.CELLS:
        print('  ',c,'list1pass',r[c]['list_x_first']['correct'],r[c]['list_y_first']['correct'],'2nd pass used',r[c]['list2pass_x_first']['second_pass_used'],r[c]['list2pass_y_first']['second_pass_used'],'floor x/y',r[c]['floor']['answers_x'],r[c]['floor']['answers_y'])
        for lane in ['soft','soft_normed']:
            print('     ',lane,'x',[v['answers_x'] for v in r[c][lane].values()],'y',[v['answers_y'] for v in r[c][lane].values()])
    # confidence of hard lookups: valid vs missing key
    val=[max(p) for p in r['x_only']['hard_x_first']['probs']]+[max(p) for p in r['y_only']['hard_y_first']['probs']]
    mis=[max(p) for p in r['x_only']['hard_y_first']['probs']]+[max(p) for p in r['y_only']['hard_x_first']['probs']]
    print('   top prob: valid key min/median',round(min(val),3),round(sorted(val)[len(val)//2],3),' missing key median/max',round(sorted(mis)[len(mis)//2],3),round(max(mis),3))
    b=fork.stage_b(lab,kind,fork.SEEDS['dev_b'],fork.N['dev'])
    for who,v in b['senders'].items():
        print('  sender',who,'top2 true pair',v['top2_is_true_pair'],'lanes',{l:(s['correct'],s['when_sender_top1_not_valid']) for l,s in v['lanes'].items()})
