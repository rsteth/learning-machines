"""Collect documented functions from this Python's standard library as unlabeled calibration text.

Nothing here comes from the benchmark. Each function is normalised with the same identifier
stripping the experiments apply to MBPP (which also removes its docstring), and the first line
of its docstring is kept separately as a plain-language description. Functions whose stripped
code equals any MBPP program's are dropped. The output is reproducible from the interpreter
version and is not committed; its hash is recorded by the experiment that uses it.
"""
import ast, hashlib, json, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from run import strip  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SEED, MIN_TOKENS, MAX_TOKENS, MIN_DOC = 4711, 16, 256, 20
SKIP = {'site-packages', 'test', 'tests', 'idlelib', 'lib2to3', 'turtledemo', '__pycache__'}


def build():
    st = AutoTokenizer.from_pretrained(ROOT / 'models' / 'sender', local_files_only=True)
    qt = AutoTokenizer.from_pretrained(ROOT / 'models' / 'receiver', local_files_only=True)
    root = Path(sys.base_prefix) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}'
    benchmark = set()
    for r in json.loads((ROOT / 'mbpp.json').read_text()):
        try: benchmark.add(strip(r['code']))
        except (SyntaxError, ValueError): pass
    items, seen, dropped = [], set(), 0
    for f in sorted(p for p in root.rglob('*.py') if not (set(p.relative_to(root).parts) & SKIP)):
        try: tree = ast.parse(f.read_text(encoding='utf-8'))
        except (SyntaxError, UnicodeDecodeError, ValueError): continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef): continue
            doc = ast.get_docstring(node)
            if not doc: continue
            first = ' '.join(doc.strip().split('\n')[0].split())
            if len(first) < MIN_DOC: continue
            try: code = strip(ast.unparse(node))
            except (SyntaxError, ValueError, RecursionError): continue
            if code in benchmark: dropped += 1; continue
            if code in seen: continue
            n = len(st.encode(code, add_special_tokens=False))
            if not (MIN_TOKENS <= n <= MAX_TOKENS and len(qt.encode(code, add_special_tokens=False)) >= 8): continue
            seen.add(code); items.append(dict(file=str(f.relative_to(root)), name=node.name, code=code, doc=first, tokens=n))
    random.Random(SEED).shuffle(items)
    payload = dict(python=sys.version.split()[0], seed=SEED, count=len(items), dropped_as_benchmark_duplicates=dropped, items=items)
    return payload


if __name__ == '__main__':
    out = build(); target = HERE / 'stdlib-corpus.json'
    target.write_text(json.dumps(out))
    print(out['python'], out['count'], 'functions', hashlib.sha256(target.read_bytes()).hexdigest()[:16])
