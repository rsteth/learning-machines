from pathlib import Path
import argparse,hashlib,json,os
p=Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('result');a.add_argument('output',nargs='?',default='viewer.html');c=a.parse_args()
source=(p/c.result).read_bytes(); d=json.loads(source); assert len(d['examples']) and d['stats']
extra=p/'self-cache-diagnostic.json'
if extra.exists():
    diag=json.loads(extra.read_text())
    if diag['baseline_sha256']==hashlib.sha256(source).hexdigest(): d['diagnostic']={k:v for k,v in diag.items() if k!='rows'}
text=(p/'viewer-template.html').read_text(); assert text.count('EMBED_RESULTS_HERE')==1
out=p/c.output; tmp=out.with_suffix('.tmp');tmp.write_text(text.replace('EMBED_RESULTS_HERE',json.dumps(d,ensure_ascii=True).replace('<','\\u003c')))
os.replace(tmp,out)
