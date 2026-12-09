"""Why did sixteen slots do worse than eight? A look back, made after the sweep's results were known.

Exploratory: nothing here was fixed before sweep.py ran, and the lane totals (hits and mean cost for
2, 4, 8 and 16 slots and the whole cache) had been seen when this was written. What had not been
looked at is how those costs vary with the length of the program, or what the slots look like.

Part 1 needs no model. Programs differ in length, so the number of cache entries averaged into each
slot differs inside every lane. It reads the per-candidate scores saved in sweep.json and counts
tokens. Part 2 runs frozen Qwen once over the 280 test programs and the 96 calibration programs and
measures the slots themselves.

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python frontier/slots.py [--scores-only]
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

SLOTS, CHOICES = [2, 4, 8, 16], 8
LENGTH_BINS = [(1, 16), (17, 32), (33, 48), (49, 64), (65, 96), (97, 256)]             # tokens in the program
PER_SLOT_BINS = [(1, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 9), (9, 14), (14, 24), (24, 999)]   # entries per slot, (above, up to]
DESIGN = {
    "question": "Is sixteen slots worse than eight because each slot averages fewer cache entries, or because there are more slots?",
    "status": "exploratory and post hoc; written after sweep.json's lane totals were known, before any breakdown by length was looked at",
    "measures": {
        "cost": "Qwen's mean NLL on the task description with the candidate's slots in front, minus the same with nothing in front",
        "excess": "the same NLL minus the NLL with that candidate's whole, unaveraged cache in front: what averaging to k slots costs, "
                  "for the same program in the same task",
        "sixteen_minus_eight": "NLL with 16 slots minus NLL with 8, same program, same task",
    },
    "unit": "rows are (task, candidate); a program appears in several tasks, so rows are averaged per program (280 programs) and "
            "intervals resample programs. Candidates that are the right program for the task are reported apart from the other seven.",
    "predictions_written_before_computing": [
        "If entries per slot drives the harm: the 16-minus-8 difference depends on program length, and the excess for the four "
        "lanes falls on one curve when plotted against entries per slot.",
        "If the number of slots drives it: the 16-minus-8 difference is about the same at every length, and at equal entries per "
        "slot the lanes separate, more slots costing more.",
        "Either way, a program with no more tokens than slots is not averaged at all, so its excess should be zero.",
    ],
    "part_2": "Mechanism check only. For each program and slot count: how far its slots sit from the average cache (the per-slot "
              "mean over the 96 calibration programs), how far they sit from the entries they replaced, and their length "
              "against a real entry's. Distance from the average rises with slot count by arithmetic and the whole cache is the "
              "farthest of all, so the totals cannot test anything; the question is whether, inside one lane, distance predicts a "
              "program's excess beyond what its length already does.",
    "added_after_the_first_tables": "The harm turned out to sit where a slot averages two or three entries and to vanish where it "
        "holds one. Two more breakdowns were then added to tell 'any lightly averaged slot' from 'the first token being averaged': "
        "excess by the number of tokens in the first slot, and excess by exact program length across the point where the first "
        "slot goes from one token to two. Just below that point almost every other slot already averages two.",
    "limits": "One run, one task, one receiver. Program length is not assigned at random: longer programs differ in other ways. "
              "With tokens = entries per slot x slots, any two of the three fix the third, so length and entries per slot cannot be "
              "separated inside one lane.",
}


def boot(values, seed=0, draws=4000):
    a = np.asarray(values, float)
    if len(a) == 0: return None
    rng = np.random.default_rng(seed); m = a[rng.integers(len(a), size=(draws, len(a)))].mean(1)
    return [float(a.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def ranks(a):
    a = np.asarray(a, float); order = a.argsort(kind='stable'); r = np.empty(len(a)); r[order] = np.arange(len(a))
    for v in np.unique(a):
        same = a == v
        if same.sum() > 1: r[same] = r[same].mean()
    return r


def spearman(x, y, seed=0, draws=2000):
    x, y = np.asarray(x, float), np.asarray(y, float); rng = np.random.default_rng(seed)
    one = lambda i: float(np.corrcoef(ranks(x[i]), ranks(y[i]))[0, 1])
    reps = [one(rng.integers(len(x), size=len(x))) for _ in range(draws)]
    return [one(np.arange(len(x))), float(np.nanquantile(reps, .025)), float(np.nanquantile(reps, .975))]


def scores_part(prior, sweep, tasks):
    from transformers import AutoTokenizer
    count, opening = {}, {}
    for who in ('receiver', 'sender'):
        tok = AutoTokenizer.from_pretrained(ROOT / 'models' / who, local_files_only=True, trust_remote_code=False)
        for _, code in tasks.values():
            key = ' '.join(tok.convert_ids_to_tokens(tok.encode(code, add_special_tokens=False)[:2])); opening.setdefault(who, {}); opening[who][key] = opening[who].get(key, 0) + 1
        count[who] = {t: min(256, len(tok.encode(code, add_special_tokens=False))) for t, (_, code) in tasks.items()}
    rows_prior = prior['examples']['fresh']; scored = sweep['examples']; lanes = sweep['lanes']
    assert [e['id'] for e in rows_prior] == [r['id'] for r in scored]
    order = sorted({c for e in rows_prior for c in e['candidates']} | {e['id'] for e in rows_prior})
    nq, ns = count['receiver'], count['sender']

    # ---- gates: the token counts and the indexing must reproduce what sweep.json recorded ---------------------
    rank = lambda sc, g: sorted(range(CHOICES), key=lambda i: (sc[i], i)).index(g) + 1
    gate = {
        'mean_tokens_qwen': [float(np.mean([nq[t] for t in order])), lanes['own_whole']['mean_slots']],
        'mean_slots_own_16': [float(np.mean([min(16, nq[t]) for t in order])), lanes['own_16']['mean_slots']],
        'mean_slots_vector_16': [float(np.mean([min(16, ns[t]) for t in order])), lanes['vector_16']['mean_slots']],
    }
    for name in ('own_8', 'own_16', 'vector_8', 'vector_16', 'own_whole'):
        gate['hits_' + name] = [sum(rank(r['scores'][name], r['gold']) == 1 for r in scored), lanes[name]['hits']]
        gate['cost_' + name] = [float(np.mean([r['scores'][name][r['gold']] - r['scores']['empty'][0] for r in scored])), lanes[name]['gold_minus_empty'][0]]
    gate_passed = all(abs(a - b) < 1e-6 for a, b in gate.values())

    # ---- one row per (task, candidate) ----------------------------------------------------------------------
    rows = []
    for e, r in zip(rows_prior, scored):
        for i, c in enumerate(e['candidates']):
            row = dict(task=r['id'], prog=c, gold=i == r['gold'], empty=r['scores']['empty'][0], whole=r['scores']['own_whole'][i])
            for k in SLOTS: row[f'own_{k}'] = r['scores'][f'own_{k}'][i]; row[f'vector_{k}'] = r['scores'][f'vector_{k}'][i]
            rows.append(row)

    def per_program(value, gold):
        """Mean of value(row) over a program's rows, as the right program (gold) or as one of the others."""
        acc = {}
        for row in rows:
            if row['gold'] == gold: acc.setdefault(row['prog'], []).append(value(row))
        return {p: float(np.mean(v)) for p, v in acc.items()}

    in_bin = lambda n, b: b[0] <= n <= b[1]
    label = lambda b: f'{b[0]}-{b[1]}' if b[1] < 256 else f'{b[0]}+'

    # ---- 1a. sixteen minus eight, by program length ------------------------------------------------------------
    by_length = {}
    for kind, n_of in (('own', nq), ('vector', ns)):
        diff = lambda row: row[f'{kind}_16'] - row[f'{kind}_8']
        others, right = per_program(diff, False), per_program(diff, True)
        table = []
        for b in LENGTH_BINS:
            po = [p for p in others if in_bin(n_of[p], b)]; pr = [p for p in right if in_bin(n_of[p], b)]
            gold_tasks = [r for e, r in zip(rows_prior, scored) if in_bin(n_of[e['candidates'][r['gold']]], b)]
            table.append(dict(tokens=label(b), programs=len(po), mean_tokens=float(np.mean([n_of[p] for p in po])) if po else None,
                              sixteen_minus_eight_other=boot([others[p] for p in po], 1), sixteen_minus_eight_right=boot([right[p] for p in pr], 2),
                              tasks_with_right_program_here=len(gold_tasks),
                              top1_8=sum(rank(r['scores'][f'{kind}_8'], r['gold']) == 1 for r in gold_tasks),
                              top1_16=sum(rank(r['scores'][f'{kind}_16'], r['gold']) == 1 for r in gold_tasks)))
        po = sorted(others); pr = sorted(right)
        by_length[kind] = dict(bins=table, all_other=boot([others[p] for p in po], 3), all_right=boot([right[p] for p in pr], 4),
                               spearman_length_vs_difference_other=spearman([n_of[p] for p in po], [others[p] for p in po], 5),
                               spearman_length_vs_difference_right=spearman([n_of[p] for p in pr], [right[p] for p in pr], 6))

    # ---- 1b. does the excess over the whole cache fall on one curve against entries per slot? ------------------
    per_slot = lambda p, k: nq[p] / min(k, nq[p])
    collapse = {'other': {}, 'right': {}}; excess_other = {}
    for k in SLOTS:
        for which, gold in (('other', False), ('right', True)):
            ex = per_program(lambda row: row[f'own_{k}'] - row['whole'], gold)
            if not gold: excess_other[k] = ex
            cells = []
            for lo, hi in PER_SLOT_BINS:
                ps = [p for p in ex if (per_slot(p, k) == 1 if hi == 1 else lo < per_slot(p, k) <= hi)]
                cells.append(dict(entries_per_slot='1' if hi == 1 else f'{lo}-{hi}' if hi < 999 else f'{lo}+', programs=len(ps),
                                  excess=boot([ex[p] for p in ps], 7) if len(ps) >= 5 else None))
            collapse[which][str(k)] = cells
    # ---- 1c. added after 1a and 1b: is it every lightly averaged slot, or the first token being averaged? -------
    sizes = lambda n, k: [(i + 1) * n // min(k, n) - i * n // min(k, n) for i in range(min(k, n))]
    first_slot, boundary = {}, {}
    for k in SLOTS:
        ex = excess_other[k]; groups = {}
        for p_, v in ex.items(): groups.setdefault(min(sizes(nq[p_], k)[0], 8), []).append(v)
        first_slot[str(k)] = [dict(tokens_in_first_slot=f'{m}' if m < 8 else '8+', programs=len(v), excess=boot(v, 8) if len(v) >= 5 else [float(np.mean(v))])
                              for m, v in sorted(groups.items())]
        exact = {}
        for p_, v in ex.items():
            if k < nq[p_] < 3 * k: exact.setdefault(nq[p_], []).append(v)
        boundary[str(k)] = [dict(tokens=n, tokens_in_first_slot=sizes(n, k)[0], slots_averaging_two_or_more=sum(x >= 2 for x in sizes(n, k)),
                                 programs=len(v), excess=float(np.mean(v))) for n, v in sorted(exact.items())]
    below = [v for p_, v in excess_other[16].items() if 24 <= nq[p_] <= 31]; above = [v for p_, v in excess_other[16].items() if 32 <= nq[p_] <= 39]
    step = dict(sixteen_slots_24_to_31_tokens=boot(below, 9), sixteen_slots_32_to_39_tokens=boot(above, 10))
    # the translated vectors have no whole-cache lane, so their harm is cost against nothing, by the sender's own token count
    vec = per_program(lambda row: row['vector_16'] - row['empty'], False); exact = {}
    for p_, v in vec.items():
        if 16 < ns[p_] < 48: exact.setdefault(ns[p_], []).append(v)
    vector_step = dict(by_exact_sender_tokens=[dict(tokens=n, tokens_in_first_slot=n // 16, programs=len(v), cost=float(np.mean(v))) for n, v in sorted(exact.items())],
                       sender_24_to_31_tokens=boot([v for p_, v in vec.items() if 24 <= ns[p_] <= 31], 12),
                       sender_32_to_39_tokens=boot([v for p_, v in vec.items() if 32 <= ns[p_] <= 39], 13))
    unaveraged = [abs(row[f'own_{k}'] - row['whole']) for row in rows for k in SLOTS if nq[row['prog']] <= k]
    return dict(gate=gate, gate_passed=gate_passed, tokens=dict(qwen={str(t): nq[t] for t in order}, smollm2={str(t): ns[t] for t in order}),
                sixteen_minus_eight_by_length=by_length, excess_by_entries_per_slot=collapse,
                excess_by_tokens_in_first_slot=first_slot, excess_by_exact_length=boundary, step_at_the_first_slot=step,
                translated_vectors_16_slots=vector_step, first_two_tokens_of_the_programs={w: dict(sorted(o.items(), key=lambda kv: -kv[1])[:5]) for w, o in opening.items()},
                unaveraged_rows=dict(rows=len(unaveraged), max_abs_excess=float(max(unaveraged)) if unaveraged else None)), excess_other, order, nq


def geometry_part(prior, tasks, order, nq, excess_other):
    import torch
    from run import load, hid
    from lab import pool_to
    torch.set_num_threads(2)
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu'); dt = torch.float16 if dev.type == 'mps' else torch.float32
    qt, q = load('receiver', dev, dt)                                     # Qwen only; SmolLM2 is not needed here

    @torch.inference_mode()
    def entries(text):
        """Qwen's own keys and values before rotation, per layer, one row per token: what the sweep averaged."""
        hs = hid(q, qt, text, 0, dev)[1]; out = []
        for i, layer in enumerate(q.model.layers):
            h = layer.input_layernorm(hs[i]); out.append(torch.cat([layer.self_attn.k_proj(h), layer.self_attn.v_proj(h)], -1)[0].float().cpu())
        return out

    cal = [entries(tasks[t][1]) for t in prior['calibration_code_ids']]; layers = len(cal[0])
    centre = [torch.cat([c[l] for c in cal]).mean(0) for l in range(layers)]                      # the average real entry
    spread = [float(((torch.cat([c[l] for c in cal]) - centre[l]) ** 2).sum(1).mean()) for l in range(layers)]
    length = [float(torch.cat([c[l] for c in cal]).norm(dim=1).mean()) for l in range(layers)]
    average = {k: [torch.stack([pool_to(c[l][None], k)[0] for c in cal if c[l].shape[0] >= k]).mean(0) for l in range(layers)] for k in SLOTS}

    per_program = {}
    for n, t in enumerate(order):
        e = entries(tasks[t][1]); tokens = e[0].shape[0]; assert tokens == nq[t], (t, tokens, nq[t])
        rec = {'whole': dict(from_average_entry=float(np.mean([float(((e[l] - centre[l]) ** 2).sum(1).mean()) / spread[l] for l in range(layers)])),
                             from_replaced_entries=0.0, length=float(np.mean([float(e[l].norm(dim=1).mean()) / length[l] for l in range(layers)])),
                             first_entry_from_average_entry=float(np.mean([float(((e[l][0] - centre[l]) ** 2).sum()) / spread[l] for l in range(layers)])),
                             first_entry_length=float(np.mean([float(e[l][0].norm()) / length[l] for l in range(layers)])))}
        for k in SLOTS:
            kk = min(k, tokens); a, b, c, d, f1, f2 = [], [], [], [], [], []
            for l in range(layers):
                s = pool_to(e[l][None], kk)[0]
                a.append(float(((s - average[k][l][k - kk:]) ** 2).sum(1).mean()) / spread[l])     # short programs sit in the last slots
                b.append(float(((s - centre[l]) ** 2).sum(1).mean()) / spread[l])
                seg = torch.cat([s[i:i + 1].expand((i + 1) * tokens // kk - i * tokens // kk, -1) for i in range(kk)])
                c.append(float(((e[l] - seg) ** 2).sum(1).mean()) / spread[l]); d.append(float(s.norm(dim=1).mean()) / length[l])
                f1.append(float(((s[0] - e[l][0]) ** 2).sum()) / spread[l]); f2.append(float(((s[1:] - centre[l]) ** 2).sum(1).mean()) / spread[l] if kk > 1 else 0.0)
            rec[str(k)] = dict(from_average_cache=float(np.mean(a)), from_average_entry=float(np.mean(b)), from_replaced_entries=float(np.mean(c)), length=float(np.mean(d)),
                               first_slot_from_first_entry=float(np.mean(f1)), later_slots_from_average_entry=float(np.mean(f2)), tokens_in_first_slot=tokens // kk)
        per_program[t] = rec
        if n % 70 == 0: print('read', n, '/', len(order), flush=True)

    mean = lambda k, key: float(np.mean([per_program[t][str(k)][key] for t in order]))
    totals = {str(k): {key: mean(k, key) for key in per_program[order[0]][str(k)]} for k in SLOTS + ['whole']}

    # ---- inside one lane: does distance from the average cache predict a program's excess beyond its length? ----
    within = {}
    for k in (8, 16):
        ps = [t for t in order if t in excess_other[k] and nq[t] > k]                              # averaged programs only
        y = np.array([excess_other[k][t] for t in ps]); far = np.array([per_program[t][str(k)]['from_average_cache'] for t in ps])
        logn = np.log([nq[t] for t in ps]); z = lambda v: (v - v.mean()) / v.std()
        X = np.column_stack([np.ones(len(ps)), z(logn), z(far)]); rng = np.random.default_rng(11 + k); reps = []
        beta = np.linalg.lstsq(X, z(y), rcond=None)[0]
        for _ in range(2000):
            i = rng.integers(len(ps), size=len(ps)); Xi = np.column_stack([np.ones(len(i)), z(logn[i]), z(far[i])])
            reps.append(np.linalg.lstsq(Xi, z(y[i]), rcond=None)[0])
        lo, hi = np.quantile(reps, [.025, .975], axis=0)
        within[str(k)] = dict(programs=len(ps), spearman_excess_vs_distance=spearman(far, y, 21), spearman_excess_vs_length=spearman(logn, y, 22),
                              spearman_distance_vs_length=spearman(logn, far, 23),
                              standardised_fit=dict(log_tokens=[float(beta[1]), float(lo[1]), float(hi[1])], distance=[float(beta[2]), float(lo[2]), float(hi[2])]))
    by_per_slot = {}
    for k in SLOTS:
        cells = []
        for lo, hi in PER_SLOT_BINS:
            m = lambda t: nq[t] / min(k, nq[t])
            ps = [t for t in order if t in excess_other[k] and (m(t) == 1 if hi == 1 else lo < m(t) <= hi)]
            if len(ps) < 5: continue
            cell = dict(entries_per_slot='1' if hi == 1 else f'{lo}-{hi}' if hi < 999 else f'{lo}+', programs=len(ps), excess_other=float(np.mean([excess_other[k][t] for t in ps])))
            for key in per_program[ps[0]][str(k)]: cell[key] = float(np.mean([per_program[t][str(k)][key] for t in ps]))
            cells.append(cell)
        by_per_slot[str(k)] = cells
    return dict(device=str(dev), dtype=str(dt), torch=torch.__version__, calibration_programs=len(cal), totals=totals, within_lane=within, by_entries_per_slot=by_per_slot,
                per_program={str(t): per_program[t] for t in order})


def show(part):
    print('gates', 'passed' if part['gate_passed'] else 'FAILED')
    for name, (a, b) in part['gate'].items(): print(f'  {name:22s} {a:10.4f} {b:10.4f}')
    u = part['unaveraged_rows']; print(f"rows where the program has no more tokens than slots: {u['rows']}, largest |excess| {u['max_abs_excess']}")
    fmt = lambda v: '        --        ' if v is None else f'{v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]'
    for kind, d in part['sixteen_minus_eight_by_length'].items():
        print(f'\n16 slots minus 8, {kind} lanes, by program length (positive: sixteen is worse)')
        print('  tokens   programs   other candidates      right program      top-1 at 8 / 16 / tasks')
        for b in d['bins']:
            print(f"  {b['tokens']:8s} {b['programs']:5d}     {fmt(b['sixteen_minus_eight_other'])}   {fmt(b['sixteen_minus_eight_right'])}   {b['top1_8']:3d} / {b['top1_16']:3d} / {b['tasks_with_right_program_here']}")
        print(f"  all                {fmt(d['all_other'])}   {fmt(d['all_right'])}")
        print(f"  rank correlation of length with the difference: other {fmt(d['spearman_length_vs_difference_other'])}, right {fmt(d['spearman_length_vs_difference_right'])}")
    for which in ('other', 'right'):
        print(f'\nexcess over the whole cache by entries per slot, {which} candidates (programs in brackets)')
        table = part['excess_by_entries_per_slot'][which]
        print('  per slot ' + ''.join('%22s' % (k + ' slots') for k in table))
        for i, (lo, hi) in enumerate(PER_SLOT_BINS):
            cells = [table[k][i] for k in table]
            cell = lambda c: ('%+.2f' % c['excess'][0] if c['excess'] else '--') + ' (%d)' % c['programs']
            print('  %-8s ' % cells[0]['entries_per_slot'] + ''.join('%22s' % cell(c) for c in cells))


def show_first_slot(part):
    print('\nexcess over the whole cache, other candidates, by tokens in the first slot')
    for k, cells in part['excess_by_tokens_in_first_slot'].items():
        print(f'  {k:>2s} slots: ' + '  '.join('%s: %+.2f (%d)' % (c['tokens_in_first_slot'], c['excess'][0], c['programs']) for c in cells))
    print('\n16 slots, by exact program length: first slot | slots averaging 2+ | excess (programs)')
    for c in part['excess_by_exact_length']['16']:
        if 24 <= c['tokens'] <= 39: print('   %3d tokens   %d   %2d/16   %+.2f (%d)' % (c['tokens'], c['tokens_in_first_slot'], c['slots_averaging_two_or_more'], c['excess'], c['programs']))
    print('  ', part['step_at_the_first_slot'])
    v = part['translated_vectors_16_slots']; print('translated vectors, 16 slots, cost against nothing:', {k: v[k] for k in v if k != 'by_exact_sender_tokens'})
    print('first two tokens of the programs, calibration included:', part['first_two_tokens_of_the_programs'])


if __name__ == '__main__':
    t0 = time.perf_counter()
    prior = json.loads((ROOT / 'interference' / 'confirm.json').read_text()); sweep = json.loads((HERE / 'sweep.json').read_text())
    from run import strip
    need = set(prior['calibration_code_ids']) | {c for e in prior['examples']['fresh'] for c in e['candidates']} | {e['id'] for e in prior['examples']['fresh']}
    tasks = {r['task_id']: (r['prompt'], strip(r['code'])) for r in json.loads((ROOT / 'mbpp.json').read_text()) if r['task_id'] in need}
    part, excess_other, order, nq = scores_part(prior, sweep, tasks)
    show(part); show_first_slot(part)
    out = dict(design=DESIGN, scores=part)
    if '--scores-only' not in sys.argv and part['gate_passed']:
        g = geometry_part(prior, tasks, order, nq, excess_other); out['slots'] = g
        print('\nthe slots themselves (distances in units of the spread of real entries; length against a real entry)')
        print('  slots   from average cache   from average entry   from replaced entries   length')
        for k, v in g['totals'].items():
            print(f"  {k:6s} {v.get('from_average_cache', float('nan')):12.3f} {v['from_average_entry']:20.3f} {v['from_replaced_entries']:22.3f} {v['length']:12.3f}")
        for k, cells in g['by_entries_per_slot'].items():
            print(f'  {k} slots, by entries per slot: excess | from average cache | from replaced entries | length | first slot from first entry | later slots from average entry')
            for c in cells:
                print('    %-6s (%3d)  %+.2f  %6.3f  %6.3f  %6.3f  %6.3f  %6.3f' % (c['entries_per_slot'], c['programs'], c['excess_other'], c['from_average_cache'], c['from_replaced_entries'], c['length'], c['first_slot_from_first_entry'], c['later_slots_from_average_entry']))
        for k, w in g['within_lane'].items():
            print(f"  inside the {k}-slot lane ({w['programs']} programs): excess vs distance {w['spearman_excess_vs_distance'][0]:+.2f}, vs length {w['spearman_excess_vs_length'][0]:+.2f}, "
                  f"distance vs length {w['spearman_distance_vs_length'][0]:+.2f}; fit: length {w['standardised_fit']['log_tokens']}, distance {w['standardised_fit']['distance']}")
    out['elapsed_s'] = time.perf_counter() - t0
    if '--scores-only' not in sys.argv:
        target = HERE / 'slots.json'; tmp = target.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(target)
        print('wrote', target.name, round(out['elapsed_s']), 's')
