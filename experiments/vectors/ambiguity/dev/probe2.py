import sys, json, random, torch
sys.path.insert(0,'ambiguity')
import fork
lab=fork.Lab()
D=[('{"J":"U","K":"R","M":"T","P":"Q","S":"L","W":"N"}','K','R'),
   ('{"T":"M","L":"Z","Q":"J","R":"W","N":"K","U":"P"}','S|Q','J'),
   ('{"P":"K","Z":"S","J":"N","M":"U","W":"T","L":"R"}','W|J','T'),
   ('{"R":"Q","K":"Z","U":"L","N":"M","S":"W","T":"J"}','P|N','M'),
   ('{"M":"S","Q":"T","Z":"K","L":"P","J":"W","U":"R"}','L|N','P')]
def shots(join,rule):
    return rule+"".join(f"Dictionary: {d}\nKey: {k.replace('|',join+' ')}\nValue: {v}\n\n" for d,k,v in D)
variants={
 'shots_or':(shots(' or',"Look up the value for the key. If two keys are given, use the first one that is in the dictionary.\n"),' or'),
 'shots_or_norule':(shots(' or',"Look up the value for the key.\n"),' or'),
 'shots_else':(shots(', else',"Look up the value for the key. If the key is missing, use the fallback key.\n"),', else'),
 'shots_then':(shots(' then',"Look up the value for the first key that is in the dictionary.\n"),' then'),
}
for name,(head,join) in variants.items():
    fork.receiver_template=lambda kind,edges,head=head:(head+"Dictionary: "+fork.as_json(edges)+"\nKey:","\nValue:")
    lab.or_ids=lab.qt.encode(join,add_special_tokens=False)
    maps,r=fork.stage_a(lab,'x',fork.SEEDS['dev_a'],fork.N['dev'],soft=True)
    g=fork.gate_a(r); print(name,'min',round(min(g.values()),2),{k:round(v,2) for k,v in g.items()})
    for c in fork.CELLS:
        print('  ',c,'floor x/y',r[c]['floor']['answers_x'],r[c]['floor']['answers_y'],'soft x',[v['answers_x'] for v in r[c]['soft'].values()],'y',[v['answers_y'] for v in r[c]['soft'].values()])
