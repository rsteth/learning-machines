"""Fresh-seed retry with dictionary-style lookups. V1 files remain unchanged."""
import hashlib,importlib.util,json,pathlib
path=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ros_v1',path/'run.py')
ros=importlib.util.module_from_spec(spec);spec.loader.exec_module(ros)
def template(kind,edges):
    if kind=='demo':
        return "Look up the value for the key.\nDictionary: {\"J\":\"U\",\"K\":\"R\"}\nKey: K\nValue: R\n\nDictionary: "+json.dumps(dict(edges),separators=(",",":"))+"\nKey:", "\nValue:"
    return "Read the table. Answer with the entry to the right of the searched key.\nQ | Y\nW | E\nKey W: E\n\nKey | Value\n"+"\n".join(a+" | "+b for a,b in edges)+"\nKey"," :"
def make(seed,n,forbidden):
    # Hold out every V1 evaluation permutation. The original source is untouched.
    forbidden.update(x['signature'] for x in json.loads((path/'results.json').read_text())['examples'])
    return original_make(seed+90000,n,forbidden)
original_make=ros.make
if __name__=='__main__':
    out=path/'v2'; out.mkdir(exist_ok=True)
    ros.root=out; ros.template=template; ros.make=make
    ros.main()
    p=out/'results.json'; j=json.loads(p.read_text())
    j.update(template_implementation="v2.py",wrapper_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
         fresh_seeds={s:v+90000 for s,v in j['scenario'].items()})
    p.write_text(json.dumps(j,indent=2))
