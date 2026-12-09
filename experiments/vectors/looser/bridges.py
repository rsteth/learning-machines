"""Looser ways of translating, and whether the bridge travels.

The strict bridge reproduces every layer of Qwen's cache by squared error. Others who report
success promise less: they calibrate on general text, send only some layers, aim at a few soft
tokens at the receiver's input, or train the translator on what the receiver does with it.
These lanes are in the spirit of that work, not replications of it.

Everything here is calibrated on documented functions from Python's standard library
(looser/corpus.py), not on the benchmark, so it also tests the open caveat from the
interference experiment: does a bridge work on programs it has not seen the like of?

All choices (penalties, the sender layer for soft tokens, checkpoints) are made on held-out
standard-library functions. The 280 fresh MBPP sets are scored once, after DESIGN was fixed.
"""
import copy, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'interference'))
from run import strip, ids, ridges, rotate, load  # noqa: E402
from lab import Lab, pool_to  # noqa: E402
from confirm import LAMBDAS, CHOICES, boot, binom_ge, sign_p  # noqa: E402

K, N_SMALL, N_LARGE, N_TRAIN, N_DEV, DOC_TOKENS = 8, 96, 2000, 2000, 80, 32
STEPS, BATCH, EVAL_EVERY, CLIP = 300, 8, 75, 1.0
RELATIVE_LR = 0.01                                       # Adam step as a fraction of each tensor's RMS
BANDS = dict(kv_low=range(0, 9), kv_mid=range(9, 19), kv_high=range(19, 28))
SOFT_LAYERS = dict(first=0, middle=14, last=27)          # index into the matched sender layers
DESIGN = {
    "question": "Does a bridge calibrated on general Python carry MBPP programs, and do looser kinds of bridge work?",
    "calibration": "documented functions from the standard library, shuffled with a fixed seed: the first "
                   f"{N_TRAIN} for fitting and training, the next {N_DEV} as dev sets of eight for every choice. "
                   "No MBPP task is used to fit or choose anything except the lane labelled mbpp96.",
    "lanes": {
        "mbpp96_kv": "reference: the code bridge from the interference experiment (96 MBPP programs). Must reproduce 117",
        "stdlib96_kv": f"the same all-layer ridge, fitted on {N_SMALL} standard-library functions",
        "stdlib2000_kv": f"the same, fitted on {N_LARGE}",
        "kv_low / kv_mid / kv_high": "the stdlib2000 bridge in layers 0-8, 9-18 or 19-27 only; Qwen's content-free "
                                     "average cache in the other layers",
        "soft_ridge": "eight soft tokens at the receiver's input: ridge from the sender's pooled state to Qwen's pooled "
                      "input embeddings; Qwen builds its own cache from them. Sender layer chosen on dev",
        "own_soft": "positive control for soft tokens: Qwen's own pooled input embeddings",
        "soft_trained": "the soft_ridge map, then trained through frozen Qwen to make each function's docstring line "
                        "likely after the cue the retrieval task uses",
        "kv_trained": "the stdlib2000 all-layer bridge, then trained the same way",
        "constant": "content-free: eight free soft tokens trained on the same objective with no input. Level only",
    },
    "controls": "every lane is also scored with each candidate given another candidate's message (the saved derangement).",
    "training": f"{STEPS} steps of {BATCH}, Adam with step size 1% of each tensor's RMS, checkpoint every {EVAL_EVERY} steps chosen by top-1 on the dev sets "
                "(loss alone can fall with a content-free message). Float32 for training; the 280 are scored in float16 "
                "like every earlier lane, and dev accuracy is reported in both.",
    "primary": [
        "T1 travel: stdlib2000_kv top-1 on the 280 against chance and against mbpp96_kv (exact McNemar).",
        "T2 looser: soft_trained and kv_trained against stdlib2000_kv.",
    ],
    "predictions": [
        "stdlib96_kv is above chance but below mbpp96_kv; stdlib2000_kv is at least level with mbpp96_kv.",
        "Middle layers carry more than the bottom or top band.",
        "soft_ridge is weak; training through the receiver improves both kinds of bridge.",
    ],
    "counts_against": "If the standard-library bridges sit at chance on MBPP, the bridge does not travel beyond the family "
                      "it was fitted on. If training through the receiver does not beat the ridge it starts from, the "
                      "looser promise bought nothing here.",
    "budget": "A training step through the receiver takes one to two seconds in float32 on this Mac, which set the number "
              "of steps; the trained lanes are a first look, not a tuned result.",
    "limits": "Standard-library code and MBPP are both Python; this is travel across kinds of Python, not across kinds "
              "of text. One sender, one receiver, one seed.",
}


class Lab2(Lab):
    def own_soft(self, text, hidden=None):
        qq = hidden or self.receiver_read(text)
        return pool_to(qq[0], K)[0].float().cpu()                # pooled input embeddings

    @torch.no_grad()
    def score_soft(self, query, soft):
        """soft: per candidate [K, d]. Mean NLL of the task after eight soft input tokens."""
        targ = ids(self.qt, query); row = torch.tensor(self.cue + targ, device=self.dev); B = len(soft)
        E = self.q.get_input_embeddings()
        emb = torch.cat([torch.stack(soft).to(self.dev, self.dt), E(row)[None].expand(B, -1, -1)], 1)
        h = self.q.model(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -len(targ) - 1:-1]
        nll = -torch.log_softmax(self.q.lm_head(h).float(), -1).gather(-1, torch.tensor(targ, device=self.dev)[None, :, None].expand(B, -1, -1)).mean(1)
        return nll.reshape(-1).cpu().tolist()


def cache32(q, kv, heads, hd):
    """Differentiable cache from kv [B, layers, K, width] for the float32 receiver."""
    B = kv.shape[0]; c = DynamicCache(config=q.config); pos = torch.arange(K, device=kv.device).reshape(1, K)
    for i in range(kv.shape[1]):
        kp, vp = kv[:, i].split(heads * hd, dim=-1)
        kp = kp.reshape(B, K, heads, hd).transpose(1, 2); vp = vp.reshape(B, K, heads, hd).transpose(1, 2)
        cos, sin = q.model.rotary_emb(kp, pos)
        c.update(kp * cos[:, None] + rotate(kp) * sin[:, None], vp, i)
    return c


def batch_nll(q, cue, docs, soft=None, kv=None, heads=None, hd=None):
    """Mean NLL of each doc (list of token ids) after the cue, given eight soft tokens or a cache."""
    dev = (soft if soft is not None else kv).device; B = len(docs); n = len(cue) + max(map(len, docs))
    x = torch.zeros((B, n), device=dev, dtype=torch.long); m = torch.zeros((B, n), device=dev, dtype=torch.long)
    for i, d in enumerate(docs):
        row = cue + d; x[i, :len(row)] = torch.tensor(row, device=dev); m[i, :len(row)] = 1
    att = torch.cat([torch.ones((B, K), device=dev, dtype=torch.long), m], 1)
    if soft is not None:
        emb = torch.cat([soft, q.get_input_embeddings()(x).to(soft.dtype)], 1)
        out = q.model(inputs_embeds=emb, attention_mask=att, use_cache=False).last_hidden_state[:, K:]
    else:
        out = q.model(input_ids=x, attention_mask=att, past_key_values=cache32(q, kv, heads, hd), use_cache=False).last_hidden_state
    hs = torch.cat([out[i, len(cue) - 1:len(cue) - 1 + len(d)] for i, d in enumerate(docs)])
    logp = torch.log_softmax(q.lm_head(hs).float(), -1).gather(1, torch.tensor([t for d in docs for t in d], device=dev)[:, None])[:, 0]
    return torch.stack([-chunk.mean() for chunk in logp.split([len(d) for d in docs])])


def main():
    smoke = '--smoke' in sys.argv; t0 = time.perf_counter()
    lab = Lab2(); torch.manual_seed(87)
    craw = (HERE / 'stdlib-corpus.json').read_bytes(); corpus = json.loads(craw)['items']
    n_train, n_dev = (160, 24) if smoke else (N_TRAIN, N_DEV)
    n_small, n_large = (48, 120) if smoke else (N_SMALL, N_LARGE)
    assert len(corpus) >= n_train + n_dev
    raw = (ROOT / 'interference' / 'confirm.json').read_bytes(); prior = json.loads(raw)
    rows = prior['examples']['fresh'][:8 if smoke else None]
    need = set(prior['calibration_code_ids']) | {c for e in rows for c in e['candidates']}
    tasks = {r['task_id']: (r['prompt'], strip(r['code'])) for r in json.loads((ROOT / 'mbpp.json').read_text()) if r['task_id'] in need}
    mbpp_codes = {v[1] for v in tasks.values()}
    assert not any(it['code'] in mbpp_codes for it in corpus[:n_train + n_dev]), 'a library function duplicates an MBPP program'

    # ---- read everything once -----------------------------------------------------------------------
    @torch.no_grad()
    def read(code):
        hidden = lab.receiver_read(code)
        return dict(sx=torch.stack(lab.sender_states(code, K)).half(), kv=torch.stack(lab.own_kv(code, K, hidden)).half(), emb=lab.own_soft(code, hidden).half())
    lib = []
    for n, it in enumerate(corpus[:n_train + n_dev]):
        r = read(it['code']); r['doc'] = ids(lab.qt, it['doc'])[:DOC_TOKENS]; lib.append(r)
        if n % 500 == 0: print('read library', n, round(time.perf_counter() - t0), 's', flush=True)
    train, dev = lib[:n_train], lib[n_train:]
    cal = [read(tasks[i][1]) for i in prior['calibration_code_ids']]
    order = sorted({c for e in rows for c in e['candidates']}); enc = {t: read(tasks[t][1]) for t in order}
    print('read all', round(time.perf_counter() - t0), 's', flush=True)

    def XY(items, key):       # per layer lists of [K, d] rows, as Lab.fit expects
        return ([[it['sx'][i].float() for it in items] for i in range(lab.nc)], [[it[key][i].float() for it in items] for i in range(lab.nc)])
    def choose(items, key, split):
        X, Y = XY(items, key); a, b = range(split), range(split, len(items))
        held = {lam: float(np.mean(lab.r2(lab.fit(X, Y, lam, a), X, Y, b))) for lam in LAMBDAS}
        lam = max(held, key=held.get); return lab.fit(X, Y, lam), lam, held
    kv_of = lambda maps, it: lab.translate(maps, [it['sx'][i].float() for i in range(lab.nc)])

    bridges, picked = {}, {}
    bridges['mbpp96_kv'], picked['mbpp96_kv'], _ = choose(cal, 'kv', 72)
    bridges['stdlib96_kv'], picked['stdlib96_kv'], _ = choose(train[:n_small], 'kv', n_small * 3 // 4)
    bridges['stdlib2000_kv'], picked['stdlib2000_kv'], _ = choose(train[:n_large], 'kv', n_large * 9 // 10)
    average = [torch.stack([it['kv'][i].float() for it in train[:n_large]]).mean(0) for i in range(lab.nc)]

    # ---- dev sets of eight, used for every choice ---------------------------------------------------
    rng = random.Random(20270101); dev_sets = []
    for j in range(len(dev)):
        cs = [j, *rng.sample([i for i in range(len(dev)) if i != j], CHOICES - 1)]; rng.shuffle(cs); dev_sets.append((cs, cs.index(j)))
    cue = lab.cue

    def dev_top1(q, message, soft):
        """message(item) -> [K, d] soft tokens or [layers, K, width] cache, on q's device and dtype."""
        hit = 0
        with torch.no_grad():
            p = next(q.parameters()); made = [message(it).to(p.device, p.dtype) for it in dev]
            for j, (cs, gold) in enumerate(dev_sets):
                m = torch.stack([made[i] for i in cs])
                nll = batch_nll(q, cue, [dev[j]['doc']] * len(cs), soft=m if soft else None, kv=None if soft else m, heads=lab.heads, hd=lab.hd)
                hit += int(nll.argmin()) == gold
        return hit / len(dev_sets)

    # soft tokens by ridge: which sender layer? chosen on dev, in float16 like the final scoring
    soft_maps, soft_dev = {}, {}
    for name, li in SOFT_LAYERS.items():
        x = torch.cat([it['sx'][li].float() for it in train[:n_large]]); y = torch.cat([it['emb'].float() for it in train[:n_large]])
        best = None
        for lam in LAMBDAS:
            fit_rows = n_large * 9 // 10 * K
            mu, sd, ym, w = ridges(x[:fit_rows], y[:fit_rows], lam)
            r2 = 1 - float(((((x[fit_rows:] - mu) / sd) @ w + ym - y[fit_rows:]) ** 2).sum() / ((y[fit_rows:] - ym) ** 2).sum())
            if best is None or r2 > best[0]: best = (r2, lam)
        soft_maps[name] = ridges(x, y, best[1]); mu, sd, ym, w = soft_maps[name]
        soft_dev[name] = dict(penalty=best[1], heldout_r2=best[0],
                              dev_top1=dev_top1(lab.q, lambda it, li=li, mp=soft_maps[name]: ((it['sx'][li].float() - mp[0]) / mp[1]) @ mp[3] + mp[2], True))
    soft_layer = max(soft_dev, key=lambda n: soft_dev[n]['dev_top1']); li = SOFT_LAYERS[soft_layer]
    print('soft-token sender layer', soft_layer, soft_dev, flush=True)

    # ---- training through the frozen receiver (float32) ----------------------------------------------
    del lab.s; qt32, q32 = load('receiver', lab.dev, torch.float32); dev32 = lab.dev
    def train_lane(name):
        torch.manual_seed(20270102); rng = random.Random(20270103)
        if name == 'soft_trained':
            mu, sd, ym, w = [t.to(dev32) for t in soft_maps[soft_layer]]
            W = torch.nn.Parameter(w.clone()); b = torch.nn.Parameter(ym.clone()); params = [W, b]
            feats = lambda its: torch.stack([it['sx'][li].float() for it in its]).to(dev32)
            message = lambda its: ((feats(its) - mu) / sd) @ W + b
            export = lambda: (mu.cpu(), sd.cpu(), b.detach().cpu(), W.detach().cpu())
        elif name == 'kv_trained':
            maps = [[t.to(dev32) for t in m] for m in bridges['stdlib2000_kv']]
            W = torch.nn.Parameter(torch.stack([m[3] for m in maps])); b = torch.nn.Parameter(torch.stack([m[2] for m in maps]))
            mu = torch.stack([m[0] for m in maps]); sd = torch.stack([m[1] for m in maps]); params = [W, b]
            feats = lambda its: torch.stack([it['sx'].float() for it in its]).to(dev32)                 # [B, layers, K, 960]
            message = lambda its: torch.einsum('blkf,lfo->blko', (feats(its) - mu[None, :, None]) / sd[None, :, None], W) + b[None, :, None]
            export = lambda: [(mu[i].cpu(), sd[i].cpu(), b[i].detach().cpu(), W[i].detach().cpu()) for i in range(lab.nc)]
        else:                                                                                              # constant
            init = torch.stack([it['emb'].float() for it in train[:n_large]]).mean(0).to(dev32)
            P = torch.nn.Parameter(init.clone()); params = [P]
            message = lambda its: P[None].expand(len(its), -1, -1); export = lambda: P.detach().cpu()
        soft = name != 'kv_trained'
        # step size relative to each tensor's own scale, so a ridge solution is not swamped in a few steps
        opt = torch.optim.Adam([dict(params=[t], lr=max(1e-7, RELATIVE_LR * float(t.detach().pow(2).mean().sqrt()))) for t in params]); curve = []; best = (-1, None, 0); t1 = time.perf_counter()
        steps = 20 if smoke else STEPS; every = 10 if smoke else EVAL_EVERY
        def dev_now():
            if name == 'constant':                                    # no content: judge by dev loss instead
                with torch.no_grad():
                    return -float(torch.cat([batch_nll(q32, cue, [it['doc'] for it in dev[i:i + 16]], soft=message(dev[i:i + 16])) for i in range(0, len(dev), 16)]).mean())
            return dev_top1(q32, lambda it: message([it])[0], soft)
        start = dev_now(); best = (start, copy.deepcopy(export()), 0); curve.append(dict(step=0, dev=start))
        for step in range(1, steps + 1):
            its = rng.sample(train, BATCH); m = message(its)
            loss = batch_nll(q32, cue, [it['doc'] for it in its], soft=m if soft else None, kv=None if soft else m, heads=lab.heads, hd=lab.hd).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, CLIP); opt.step()
            if step % every == 0:
                d = dev_now(); curve.append(dict(step=step, loss=float(loss.detach()), dev=d))
                if d > best[0]: best = (d, copy.deepcopy(export()), step)
                print(name, 'step', step, 'loss', round(float(loss.detach()), 3), 'dev', round(d, 3), round(time.perf_counter() - t1), 's', flush=True)
        return best[1], dict(curve=curve, chosen_step=best[2], dev_float32=best[0], trainable_parameters=sum(p.numel() for p in params))
    trained, notes = {}, {}
    for name in ['soft_trained', 'kv_trained', 'constant']:
        trained[name], notes[name] = train_lane(name)
    del q32
    if lab.dev.type == 'mps': torch.mps.empty_cache()

    # ---- messages for the 280, and the float16 check on dev -------------------------------------------
    soft_of = lambda mp, it: ((it['sx'][li].float() - mp[0]) / mp[1]) @ mp[3] + mp[2]
    def banded(it, band):
        full = kv_of(bridges['stdlib2000_kv'], it); return [full[i] if i in band else average[i] for i in range(lab.nc)]
    KV = {'mbpp96_kv': lambda it: kv_of(bridges['mbpp96_kv'], it), 'stdlib96_kv': lambda it: kv_of(bridges['stdlib96_kv'], it),
          'stdlib2000_kv': lambda it: kv_of(bridges['stdlib2000_kv'], it), 'kv_trained': lambda it: kv_of(trained['kv_trained'], it),
          **{name: (lambda it, band=band: banded(it, band)) for name, band in BANDS.items()}}
    SOFT = {'soft_ridge': lambda it: soft_of(soft_maps[soft_layer], it), 'own_soft': lambda it: it['emb'].float(),
            'soft_trained': lambda it: soft_of(trained['soft_trained'], it)}
    notes['soft_trained']['dev_float16'] = dev_top1(lab.q, SOFT['soft_trained'], True)
    notes['kv_trained']['dev_float16'] = dev_top1(lab.q, lambda it: torch.stack(KV['kv_trained'](it)), False)
    dev_table = {name: dev_top1(lab.q, (lambda it, f=f: torch.stack(f(it))), False) for name, f in KV.items()}
    dev_table.update({name: dev_top1(lab.q, f, True) for name, f in SOFT.items()})
    print('dev top-1 (float16)', {k: round(v, 3) for k, v in dev_table.items()}, flush=True)

    msg = {name: {t: f(enc[t]) for t in order} for name, f in {**KV, **SOFT}.items()}
    scored = []
    with torch.inference_mode():
        e = rows[0]; v = [msg['mbpp96_kv'][c] for c in e['candidates']]                 # the two scoring paths must agree
        a = lab.score(tasks[e['id']][0], [''] * len(v), v)
        b_ = batch_nll(lab.q, cue, [ids(lab.qt, tasks[e['id']][0])] * len(v), kv=torch.stack([torch.stack(x) for x in v]).to(lab.dev, lab.dt), heads=lab.heads, hd=lab.hd).tolist()
        paths_agree = max(abs(x - y) for x, y in zip(a, b_)); assert paths_agree < 2e-2, paths_agree
        for n, e in enumerate(rows):
            p = tasks[e['id']][0]; cs = e['candidates']; jit = e['derangement']; blank = [''] * len(cs); sc = {}
            for name in KV:
                v = [msg[name][c] for c in cs]; sc[name] = lab.score(p, blank, v); sc[name + '_shuffled'] = lab.score(p, blank, [v[i] for i in jit])
            for name in SOFT:
                v = [msg[name][c] for c in cs]; sc[name] = lab.score_soft(p, v); sc[name + '_shuffled'] = lab.score_soft(p, [v[i] for i in jit])
            sc['constant'] = lab.score_soft(p, [trained['constant']]); sc['average_cache'] = lab.score(p, [''], [average])
            scored.append(dict(id=e['id'], gold=e['gold'], scores=sc))
            if n % 40 == 0: print('scored', n, '/', len(rows), round(time.perf_counter() - t0), 's', flush=True)

    rank = lambda sc, g: sorted(range(CHOICES), key=lambda i: (sc[i], i)).index(g) + 1
    empty = [e['scores']['empty'][0] for e in rows]; hits, lanes = {}, {}
    for name in list(KV) + list(SOFT):
        for tag in ('', '_shuffled'):
            hits[name + tag] = [rank(r['scores'][name + tag], r['gold']) == 1 for r in scored]
        h = hits[name]; n = len(h)
        lanes[name] = dict(hits=sum(h), n=n, top1=boot(h), p_above_chance=binom_ge(sum(h), n, 1 / CHOICES), shuffled_hits=sum(hits[name + '_shuffled']),
                           mrr=float(np.mean([1 / rank(r['scores'][name], r['gold']) for r in scored])),
                           gold_minus_empty=boot([r['scores'][name][r['gold']] - b for r, b in zip(scored, empty)]), dev_top1_float16=dev_table[name])
    for name in ['constant', 'average_cache']:
        lanes[name] = dict(minus_empty=boot([r['scores'][name][0] - b for r, b in zip(scored, empty)]))
    def mcnemar(a, b):
        x = sum(u and not v for u, v in zip(hits[a], hits[b])); y = sum(v and not u for u, v in zip(hits[a], hits[b]))
        return {a + '_only': x, b + '_only': y, 'p': sign_p(x, y)}
    gate = max(abs(x - y) for r, e in zip(scored, rows) for x, y in zip(r['scores']['mbpp96_kv'], e['scores']['vector_code']))
    out = dict(design=DESIGN, smoke=smoke, device=str(lab.dev), torch=torch.__version__,
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), lab_sha256=hashlib.sha256((ROOT / 'lab.py').read_bytes()).hexdigest(),
               corpus=dict(sha256=hashlib.sha256(craw).hexdigest(), python=json.loads(craw)['python'], functions=len(corpus), used=n_train + n_dev),
               prior_sha256=hashlib.sha256(raw).hexdigest(), scoring_paths_max_abs_diff=paths_agree, gate_max_abs_diff_mbpp96=gate, gate_passed=gate < 2e-3,
               penalties=picked, soft_token_layer=dict(chosen=soft_layer, candidates=soft_dev), training=notes, lanes=lanes,
               contrasts=dict(stdlib2000_vs_mbpp96=mcnemar('stdlib2000_kv', 'mbpp96_kv'), stdlib96_vs_mbpp96=mcnemar('stdlib96_kv', 'mbpp96_kv'),
                              stdlib2000_vs_stdlib96=mcnemar('stdlib2000_kv', 'stdlib96_kv'), kv_trained_vs_stdlib2000=mcnemar('kv_trained', 'stdlib2000_kv'),
                              soft_trained_vs_soft_ridge=mcnemar('soft_trained', 'soft_ridge'), soft_trained_vs_stdlib2000=mcnemar('soft_trained', 'stdlib2000_kv'),
                              kv_mid_vs_kv_low=mcnemar('kv_mid', 'kv_low'), kv_mid_vs_kv_high=mcnemar('kv_mid', 'kv_high')),
               english_hits=sum(rank(e['scores']['english'], e['gold']) == 1 for e in rows), own_cache_hits=sum(rank(e['scores']['self_kv'], e['gold']) == 1 for e in rows),
               examples=scored, elapsed_s=time.perf_counter() - t0)
    target = HERE / ('smoke.json' if smoke else 'bridges.json')
    tmp = target.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=2)); tmp.replace(target)
    print('gate', gate, out['gate_passed'])
    for name, d in lanes.items():
        print(f"{name:16s}", f"{d['hits']}/{d['n']} shuffled {d['shuffled_hits']} gold-empty {d['gold_minus_empty'][0]:+.2f}" if 'hits' in d else f"level {d['minus_empty'][0]:+.2f}")


if __name__ == '__main__':
    main()
