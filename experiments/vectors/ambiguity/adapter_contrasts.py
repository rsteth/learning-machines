"""Paired comparisons for the trained-receiver runs, from saved per-trial hits. No model is run.

Stage B with Qwen sending, 96 trials. Exact two-sided McNemar tests. The comparisons with the
two longer runs were made after their results were seen. Kept apart from adapter.py and adapter_long.py
so their recorded hashes still match their results.
"""
import hashlib, json
from math import comb
from pathlib import Path
HERE = Path(__file__).resolve().parent


def main():
    araw, lraw, sraw = [(HERE / f).read_bytes() for f in ('adapter.json', 'adapter-long.json', 'adapter-long-soft.json')]
    a, long, soft = json.loads(araw), json.loads(lraw), json.loads(sraw)
    bars, trained = a['bars']['qwen'], a['trained']
    H = {'untrained_one_symbol': bars['hard']['hits'], 'untrained_soft': bars['soft']['hits'], 'untrained_even_blend': bars['soft_top2_equal']['hits'],
         'untrained_list': bars['list']['hits'], 'untrained_list_two_pass': bars['list2pass']['hits'], 'ceiling': bars['oracle']['hits'],
         'trained_soft': trained['soft']['stage_b']['qwen']['hits'], 'trained_rerendered_400': trained['soft_rerendered']['stage_b']['qwen']['hits'],
         'trained_list': trained['list']['stage_b']['qwen']['hits'], 'trained_rerendered_1600': long['trained']['soft_rerendered']['stage_b']['qwen']['hits'],
         'trained_soft_1600': soft['trained']['soft']['stage_b']['qwen']['hits']}
    pairs = [('trained_soft', 'untrained_soft'), ('trained_rerendered_400', 'untrained_soft'), ('trained_list', 'untrained_list'),
             ('trained_list', 'untrained_list_two_pass'), ('trained_list', 'trained_soft'), ('trained_list', 'ceiling'),
             ('trained_rerendered_1600', 'untrained_soft'), ('trained_rerendered_1600', 'untrained_even_blend'),
             ('trained_rerendered_1600', 'untrained_list'), ('trained_rerendered_1600', 'untrained_list_two_pass'),
             ('trained_rerendered_1600', 'trained_list'), ('trained_rerendered_1600', 'trained_rerendered_400'),
             ('trained_soft_1600', 'trained_soft'), ('trained_soft_1600', 'untrained_soft'), ('trained_soft_1600', 'untrained_even_blend'),
             ('trained_rerendered_1600', 'trained_soft_1600'), ('trained_soft_1600', 'untrained_list_two_pass'), ('trained_soft_1600', 'trained_list')]
    out = {}
    for x, y in pairs:
        g = sum(i and not j for i, j in zip(H[x], H[y])); l = sum(j and not i for i, j in zip(H[x], H[y])); n = g + l
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(g, l) + 1)) / 2 ** n) if n else 1.0
        out[f'{x}_vs_{y}'] = {x: sum(H[x]), y: sum(H[y]), 'gained': g, 'lost': l, 'p': p}
        print(f'{x} {sum(H[x])} vs {y} {sum(H[y])}: +{g} -{l}, p = {p:.2g}')
    (HERE / 'adapter-contrasts.json').write_text(json.dumps(dict(
        adapter_sha256=hashlib.sha256(araw).hexdigest(), adapter_long_sha256=hashlib.sha256(lraw).hexdigest(),
        adapter_long_soft_sha256=hashlib.sha256(sraw).hexdigest(), contrasts=out), indent=2))


if __name__ == '__main__':
    main()
