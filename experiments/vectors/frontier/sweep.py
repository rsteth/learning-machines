"""Time against accuracy: how much does each kind of message cost to produce, and how well does it work?

Same retrieval task, same 280 fresh sets and same scoring rule as interference/confirm.py.
Three senders' worth of messages go to frozen Qwen:
  - SmolLM2 writes an English summary, capped at 5, 10, 20, 40 or 80 new tokens;
  - SmolLM2's states go through the code-fitted linear bridge into 2, 4, 8 or 16 cache slots;
  - a second copy of Qwen sends its own cache, pooled to 2, 4, 8 or 16 slots, or whole.
Plus Qwen writing the summary itself (10 and 40 tokens), and Qwen simply reading the program.

Run with nothing else on the GPU. DESIGN was fixed before the run and is copied into the output.
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'interference'))
from run import strip, ids  # noqa: E402
from lab import Lab  # noqa: E402
from confirm import LAMBDAS, CHOICES, boot, binom_ge  # noqa: E402

SLOTS, CAPS, QWEN_CAPS, WARMUP = [2, 4, 8, 16], [5, 10, 20, 40, 80], [10, 40], 6
DESIGN = {
    "question": "At what cost in sender time does each kind of message reach what accuracy?",
    "data": "the 280 fresh sets, candidates and derangements saved in interference/confirm.json; bridges are fitted on "
            "its 96 calibration programs only. Nothing is chosen on the 280.",
    "bridge": "one ridge bridge per slot count, fitted on the calibration programs pooled to that many slots, with the "
              "penalty chosen inside calibration (72 fit / 24 held out) from " + str(LAMBDAS),
    "short_programs": "a program with fewer tokens than the slot count gets one slot per token; its unused leading slots "
                      "are masked. Median program length is about 42 tokens, so 16 slots is light compression.",
    "timing": "per program for the sender, batch of one, after " + str(WARMUP) + " discarded warm-up calls per kind of work; "
              "per set of eight for the receiver. Sender time is split into reading (one forward pass over the program) "
              "and everything after it, because a sender has often read the material already.",
    "gates": "before the sweep is trusted: the 8-slot bridge lane, the 40-token summary, the program-as-text lane and "
             "Qwen's own 8-slot cache must reproduce confirm.json's scores (117, 168, 255 and 152 right).",
    "primary": [
        "H1 matched time: top-1 of the 8-slot vectors against the summary cap whose median sender time is closest to theirs.",
        "H2 matched accuracy: the shortest summary cap whose top-1 is at least that of the 8-slot vectors, and its sender time.",
        "H3 identical instances: a copy of Qwen handing over its whole cache should match Qwen reading the program (255).",
    ],
    "predictions": [
        "Summary accuracy rises with the token cap and flattens; vector accuracy rises with slots.",
        "At matched sender time the vectors beat the summary.",
        "The whole-cache lane lands within two of 255.",
    ],
    "counts_against": "If a summary of ten tokens or fewer matches the 8-slot vectors at about the same sender time, there is "
                      "no speed case for the vectors at this scale. If more slots do not help, the eight-slot squeeze was "
                      "not the limit we guessed it was.",
    "limits": "Programs here are short enough that the receiver reading them itself is the quickest route of all; that row is "
              "reported. Nothing in MBPP is too long to just read, so the case where a handoff should pay off is not tested. "
              "One Mac, one run; timings are not a deployment measurement.",
}


@torch.inference_mode()
def main():
    smoke = '--smoke' in sys.argv; t0 = time.perf_counter()
    lab = Lab(); torch.manual_seed(87)
    raw = (ROOT / 'interference' / 'confirm.json').read_bytes(); prior = json.loads(raw)
    rows = prior['examples']['fresh'][:8 if smoke else None]
    need = set(prior['calibration_code_ids']) | {c for e in rows for c in e['candidates']} | {e['id'] for e in rows}
    tasks = {r['task_id']: (r['prompt'], strip(r['code'])) for r in json.loads((ROOT / 'mbpp.json').read_text()) if r['task_id'] in need}
    cal = [tasks[i][1] for i in prior['calibration_code_ids']]
    order = sorted({c for e in rows for c in e['candidates']} | {e['id'] for e in rows})

    # ---- one bridge per slot count, penalty chosen inside calibration -----------------------------
    bridges, lam_used = {}, {}
    for k in SLOTS:
        X = [[] for _ in range(lab.nc)]; Y = [[] for _ in range(lab.nc)]
        for text in cal:
            kk = min(k, len(ids(lab.st, text)), len(ids(lab.qt, text)))   # same slot count on both sides
            xx, yy = lab.sender_states(text, kk), lab.own_kv(text, kk)
            for i in range(lab.nc): X[i].append(xx[i]); Y[i].append(yy[i])
        held = {lam: float(np.mean(lab.r2(lab.fit(X, Y, lam, range(72)), X, Y, range(72, 96)))) for lam in LAMBDAS}
        lam_used[k] = max(held, key=held.get); bridges[k] = lab.fit(X, Y, lam_used[k])
    print('bridges ready; penalties', lam_used, flush=True)

    # ---- produce every message once, timing the sender --------------------------------------------
    def work(code, timed):
        """All sender-side work for one program. Returns messages and, if timed, milliseconds per kind."""
        out, ms = {}, {}
        for k in SLOTS:
            a = lab.clock(); hidden = lab.sender_read(code); b = lab.clock()
            v = [x.to(lab.dev, lab.dt) for x in lab.translate(bridges[k], lab.sender_states(code, k, hidden))]; c = lab.clock()
            out[f'vector_{k}'] = [x.float().cpu() for x in v]; ms[f'vector_{k}'] = (1000 * (c - a), 1000 * (b - a))
        for cap in CAPS:
            a = lab.clock(); text, n = lab.summarize('smol', code, cap); c = lab.clock()
            out[f'english_{cap}'] = text; ms[f'english_{cap}'] = (1000 * (c - a), None); out[f'english_{cap}_tokens'] = n
        for k in SLOTS + [None]:
            a = lab.clock(); hidden = lab.receiver_read(code); b = lab.clock()
            v = [x.to(lab.dev, lab.dt) for x in lab.own_kv(code, k, hidden)]; c = lab.clock()
            name = f'own_{k}' if k else 'own_whole'
            out[name] = [x.float().cpu() for x in v]; ms[name] = (1000 * (c - a), 1000 * (b - a))
        for cap in QWEN_CAPS:
            a = lab.clock(); text, n = lab.summarize('qwen', code, cap); c = lab.clock()
            out[f'qwen_english_{cap}'] = text; ms[f'qwen_english_{cap}'] = (1000 * (c - a), None); out[f'qwen_english_{cap}_tokens'] = n
        return out, ms

    for text in cal[:WARMUP]: work(text, False)
    msgs, sender_ms = {}, {}
    for n, tid in enumerate(order):
        msgs[tid], ms = work(tasks[tid][1], True)
        for name, pair in ms.items(): sender_ms.setdefault(name, []).append(pair)
        if n % 40 == 0: print('produced', n, '/', len(order), round(time.perf_counter() - t0), 's', flush=True)

    # ---- score every lane, timing the receiver ----------------------------------------------------
    TEXT = [f'english_{c}' for c in CAPS] + [f'qwen_english_{c}' for c in QWEN_CAPS]
    VEC = [f'vector_{k}' for k in SLOTS] + [f'own_{k}' for k in SLOTS] + ['own_whole']
    def score_set(e, timed):
        p = tasks[e['id']][0]; cs = e['candidates']; blank = [''] * len(cs); jit = e['derangement']; sc, ms = {}, {}
        def run(name, fn):
            a = lab.clock(); sc[name] = fn(); ms[name] = 1000 * (lab.clock() - a)
        run('empty', lambda: lab.score(p, ['']))
        run('raw', lambda: lab.score(p, [tasks[c][1] for c in cs]))
        for name in TEXT: run(name, lambda name=name: lab.score(p, [msgs[c][name] for c in cs]))
        for name in VEC: run(name, lambda name=name: lab.score(p, blank, [msgs[c][name] for c in cs]))
        for k in SLOTS: run(f'shuffled_vector_{k}', lambda k=k: lab.score(p, blank, [msgs[cs[i]][f'vector_{k}'] for i in jit]))
        return sc, ms
    for e in rows[:WARMUP]: score_set(e, False)
    scored, recv_ms = [], {}
    for n, e in enumerate(rows):
        sc, ms = score_set(e, True); scored.append(dict(id=e['id'], gold=e['gold'], scores=sc))
        for name, v in ms.items(): recv_ms.setdefault(name, []).append(v)
        if n % 40 == 0: print('scored', n, '/', len(rows), round(time.perf_counter() - t0), 's', flush=True)

    # ---- gates and summary --------------------------------------------------------------------------
    pairs = {'vector_8': 'vector_code', 'english_40': 'english', 'raw': 'raw', 'own_8': 'self_kv', 'empty': 'empty', 'shuffled_vector_8': 'shuffled_vector_code'}
    gate = {a: max(abs(x - y) for r, e in zip(scored, rows) for x, y in zip(r['scores'][a], e['scores'][b])) for a, b in pairs.items()}
    rank = lambda sc, g: sorted(range(CHOICES), key=lambda i: (sc[i], i)).index(g) + 1
    lanes = {}
    read_smol = float(np.median([p[1] for p in sender_ms['vector_8']])); read_qwen = float(np.median([p[1] for p in sender_ms['own_8']]))
    for name in ['raw'] + TEXT + VEC + [f'shuffled_vector_{k}' for k in SLOTS]:
        hit = [rank(r['scores'][name], r['gold']) == 1 for r in scored]; n = len(hit)
        gold = [r['scores'][name][r['gold']] - r['scores']['empty'][0] for r in scored]
        d = dict(hits=sum(hit), n=n, top1=boot(hit), p_above_chance=binom_ge(sum(hit), n, 1 / CHOICES),
                 mrr=float(np.mean([1 / rank(r['scores'][name], r['gold']) for r in scored])), gold_minus_empty=boot(gold),
                 receiver_ms_per_set=dict(median=float(np.median(recv_ms[name])), mean=float(np.mean(recv_ms[name]))))
        if name in sender_ms:
            tot = [p[0] for p in sender_ms[name]]; base = read_qwen if name.startswith(('own', 'qwen')) else read_smol
            d['sender_ms'] = dict(median=float(np.median(tot)), mean=float(np.mean(tot)),
                                  median_on_top_of_reading=float(np.median(tot)) - base)
            if sender_ms[name][0][1] is not None: d['sender_ms']['median_reading'] = float(np.median([p[1] for p in sender_ms[name]]))
        if name in TEXT:
            d['mean_bytes'] = float(np.mean([len(msgs[t][name].encode()) for t in order]))
            d['mean_tokens'] = float(np.mean([msgs[t][name + '_tokens'] for t in order]))
        elif name in VEC:
            d['mean_slots'] = float(np.mean([msgs[t][name][0].shape[0] for t in order]))
            d['mean_bytes'] = d['mean_slots'] * lab.nc * lab.width * 2
        lanes[name] = d
    v8 = lanes['vector_8']
    closest = min(CAPS, key=lambda c: abs(lanes[f'english_{c}']['sender_ms']['median'] - v8['sender_ms']['median']))
    enough = [c for c in CAPS if lanes[f'english_{c}']['hits'] >= v8['hits']]
    headline = dict(
        H1_matched_time=dict(vector_8_hits=v8['hits'], vector_8_sender_ms=v8['sender_ms']['median'], closest_cap=closest,
                             summary_hits=lanes[f'english_{closest}']['hits'], summary_sender_ms=lanes[f'english_{closest}']['sender_ms']['median']),
        H2_matched_accuracy=dict(shortest_cap_reaching_vector_8=min(enough) if enough else None,
                                 its_sender_ms=lanes[f'english_{min(enough)}']['sender_ms']['median'] if enough else None),
        H3_identical_instances=dict(whole_cache_hits=lanes['own_whole']['hits'], reading_the_program_hits=lanes['raw']['hits']))
    out = dict(design=DESIGN, smoke=smoke, device=str(lab.dev), dtype=str(lab.dt), torch=torch.__version__,
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               lab_sha256=hashlib.sha256((ROOT / 'lab.py').read_bytes()).hexdigest(), prior_sha256=hashlib.sha256(raw).hexdigest(),
               penalties=lam_used, gate_max_abs_diff=gate, gate_passed=max(gate.values()) < 2e-3,
               median_reading_ms=dict(smollm2=read_smol, qwen=read_qwen), headline=headline, lanes=lanes,
               summaries={str(t): dict(smol_80=msgs[t]['english_80'], qwen_40=msgs[t]['qwen_english_40']) for t in order},
               examples=scored, elapsed_s=time.perf_counter() - t0)
    target = HERE / ('smoke.json' if smoke else 'sweep.json')
    tmp = target.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=2)); tmp.replace(target)
    print('gate', gate, out['gate_passed'])
    for name, d in lanes.items():
        s = d.get('sender_ms', {})
        print(f"{name:20s} {d['hits']:3d}/{d['n']}  sender {s.get('median', float('nan')):7.1f} ms (+{s.get('median_on_top_of_reading', float('nan')):6.1f})  receiver {d['receiver_ms_per_set']['median']:6.1f} ms/set  bytes {d.get('mean_bytes', float('nan')):9.0f}")
    print(json.dumps(headline, indent=1))


if __name__ == '__main__':
    main()
