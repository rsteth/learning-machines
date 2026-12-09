"""Comparisons made after bridges.py's results were seen. None of these was planned.

Reads saved per-task scores only (no model is run): bridges.json for the translation lanes and
frontier/sweep.json for the summaries and the receiver's own squeezed cache, both on the same
280 tasks. Exact two-sided McNemar tests on tasks one lane got right and the other did not.
Kept apart from bridges.py so that script's recorded hash still matches its results.
"""
import hashlib, json
from math import comb
from pathlib import Path
HERE = Path(__file__).resolve().parent

PAIRS = [('kv_high', 'stdlib2000_kv'), ('kv_high', 'mbpp96_kv'), ('kv_trained', 'mbpp96_kv'), ('kv_trained', 'kv_high'),
         ('own_soft', 'soft_ridge'),
         ('kv_trained', 'english_20'), ('kv_trained', 'english_40'), ('kv_trained', 'own_8'),
         ('kv_high', 'english_20'), ('kv_high', 'english_40'), ('kv_high', 'own_8'),
         ('stdlib2000_kv', 'english_10'), ('stdlib2000_kv', 'english_20')]


def hits(examples, lane):
    return {e['id']: min(range(8), key=lambda i: e['scores'][lane][i]) == e['gold'] for e in examples}


def main():
    braw = (HERE / 'bridges.json').read_bytes(); sraw = (HERE.parent / 'frontier' / 'sweep.json').read_bytes()
    b = json.loads(braw); s = json.loads(sraw)
    assert [(e['id'], e['gold']) for e in b['examples']] == [(e['id'], e['gold']) for e in s['examples']]
    H = {}
    for src in (s, b):
        for lane in src['examples'][0]['scores']:
            if all(len(e['scores'][lane]) == 8 for e in src['examples']): H.setdefault(lane, hits(src['examples'], lane))
    ids = [e['id'] for e in b['examples']]
    assert all(H['mbpp96_kv'][i] == H['vector_8'][i] for i in ids)        # the two files agree on the shared lane
    out = {}
    for x, y in PAIRS:
        a = sum(H[x][i] and not H[y][i] for i in ids); c = sum(H[y][i] and not H[x][i] for i in ids)
        n = a + c; p = min(1.0, 2 * sum(comb(n, k) for k in range(min(a, c) + 1)) / 2 ** n)
        out[f'{x}_vs_{y}'] = {x: sum(H[x].values()), y: sum(H[y].values()), f'{x}_only': a, f'{y}_only': c, 'p': p}
        print(f'{x} {sum(H[x].values())} vs {y} {sum(H[y].values())}: {a} / {c}, p = {p:.2g}')
    (HERE / 'posthoc.json').write_text(json.dumps(dict(
        note='Unplanned comparisons, chosen after the results were seen. Treat as description, not confirmation.',
        bridges_sha256=hashlib.sha256(braw).hexdigest(), sweep_sha256=hashlib.sha256(sraw).hexdigest(), contrasts=out), indent=2))


if __name__ == '__main__':
    main()
