"""Does the translated cache inform the receiver, or interfere with it? Confirmation on fresh tasks.

The observation being tested was found after the fact in the 48 saved cases of
mbpp-stripped.json: Qwen predicted the task description WORSE with the translated
cache than with no message, by about the same amount for the right and wrong
program. This script first reproduces the saved scores (gate), then scores tasks
that the original run never touched. No benchmark code is executed.

DESIGN below was written before any fresh task was scored and is copied into the
output unchanged.
"""
import hashlib, json, random, sys, time
from math import comb
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from run import load, pool, strip, calibration, rotate, hid, ridges, ids  # noqa: E402

SEED_ORIG, SEED_FRESH, K, CHOICES, CAL, ENGLISH_TOKENS = 87, 20261204, 8, 8, 96, 40
LAMBDAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
DESIGN = {
    "question": "Is the translated eight-slot cache a weak signal or interference?",
    "pools": {
        "orig48": "the 48 saved cases; diagnostic only, used to gate this reimplementation",
        "calibration_code": "96 usable MBPP tasks disjoint from orig48, drawn with SEED_FRESH; used only to fit "
                            "the in-distribution bridge and the content-free own-cache mean",
        "fresh": "every remaining usable MBPP task (disjoint from orig48 and calibration_code); the test",
    },
    "bridges": {
        "template": "the published recipe: 96 generated template passages, ridge lambda 1, calibration seed 88",
        "code": "a different method, labelled separately: same ridge fitted on calibration_code, lambda chosen "
                "inside calibration_code (72 fit / 24 held out) from " + str(LAMBDAS),
    },
    "lanes": {
        "empty": "no message", "raw": "candidate source as text", "english": "sender summary, 40 new tokens max",
        "self_kv": "Qwen's own cache pooled to eight slots (positive control)",
        "vector": "template bridge", "shuffled_vector": "template bridge, another candidate's cache (derangement saved)",
        "hybrid": "eight template-bridge slots then the summary", "english_shuffled_vectors": "summary with another candidate's cache",
        "vector_code": "code bridge", "shuffled_vector_code": "code bridge, deranged",
        "intercept": "content-free: the template bridge's intercept alone in all eight slots (one row per task)",
        "self_mean": "content-free: per-slot mean of Qwen's own pooled cache over calibration_code (one row per task)",
    },
    "primary": [
        "P1 level: per-task sign test that the right program's translated cache (vector) gives a higher task NLL than no message.",
        "P2 discrimination: vector top-1 against chance 1/8 (exact binomial) and mean reciprocal rank; self_kv as the positive control.",
        "P3 hybrid: top-1 of hybrid against english (exact McNemar) and against english_shuffled_vectors.",
    ],
    "predictions": [
        "P1: vector raises NLL against no message in more than 75% of fresh tasks.",
        "P2: vector top-1 is not distinguishable from 1/8 (95% interval includes it); self_kv is clearly above it.",
        "P3: hybrid is below english and not distinguishable from english_shuffled_vectors.",
        "Open, no prediction: whether vector differs from intercept (candidate-specific damage versus a generic cost of "
        "eight injected slots); whether the code bridge discriminates.",
    ],
    "secondary": "gold minus non-gold NLL gap with task-bootstrap intervals; bridge fit against Qwen's own pooled K/V "
                 "(R2 against the intercept, cosine, norm ratio, nearest-own-cache retrieval).",
    "caveat": "Candidates are drawn from a shared pool, so tasks are not independent; intervals resample tasks only.",
}


def binom_ge(k, n, p): return sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))
def sign_p(pos, neg):
    n = pos + neg
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n)
def boot(a, seed=SEED_FRESH):
    a = np.asarray(a, dtype=float); rng = np.random.default_rng(seed)
    q = np.quantile(a[rng.integers(len(a), size=(4000, len(a)))].mean(1), [.025, .975])
    return [float(a.mean()), float(q[0]), float(q[1])]


@torch.inference_mode()
def main():
    torch.set_num_threads(4); torch.manual_seed(SEED_ORIG); np.random.seed(SEED_ORIG)
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    dt = torch.float16 if dev.type == 'mps' else torch.float32
    st, s = load('sender', dev, dt); qt, q = load('receiver', dev, dt)
    nc, ds = q.config.num_hidden_layers, s.config.num_hidden_layers
    heads = q.config.num_key_value_heads; hd = q.config.hidden_size // q.config.num_attention_heads
    match = [round(i * (ds - 1) / (nc - 1)) for i in range(nc)]

    def sender_states(text):
        _, ss = hid(s, st, text, K, dev)
        return [pool(ss[j], K)[0].float().cpu() for j in match]

    def own_kv(text):
        _, qq = hid(q, qt, text, K, dev); out = []
        for i, l in enumerate(q.model.layers):
            h = l.input_layernorm(qq[i])
            out.append(pool(torch.cat([l.self_attn.k_proj(h), l.self_attn.v_proj(h)], -1), K)[0].float().cpu())
        return out

    def gather(texts):
        X = [[] for _ in range(nc)]; Y = [[] for _ in range(nc)]
        for t in texts:
            xx, yy = sender_states(t), own_kv(t)
            for i in range(nc): X[i].append(xx[i]); Y[i].append(yy[i])
        return X, Y

    def fit(X, Y, lam, rows=None):
        sel = (lambda v: v) if rows is None else (lambda v: [v[i] for i in rows])
        return [ridges(torch.cat(sel(x)), torch.cat(sel(y)), lam) for x, y in zip(X, Y)]

    def translate(maps, states):
        return [((x - mu) / sd) @ w + ym for x, (mu, sd, ym, w) in zip(states, maps)]

    def english(code):
        p = st.apply_chat_template([{'role': 'user', 'content': "Describe what the Python function does in one short English sentence. Do not copy code or names.\n" + code}], tokenize=False, add_generation_prompt=True)
        inp = st(p, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=384).input_ids.to(dev)
        out = s.generate(inp, attention_mask=torch.ones_like(inp), do_sample=False, max_new_tokens=ENGLISH_TOKENS, pad_token_id=st.eos_token_id)
        return st.decode(out[0, inp.shape[1]:], skip_special_tokens=True).strip()

    def cache(vectors):
        if vectors is None: return None
        c = DynamicCache(config=q.config); pos = torch.arange(K, device=dev).reshape(1, K)
        for i in range(nc):
            v = torch.stack([x[i] for x in vectors]).to(dev, dt); kp, vp = v.split(heads * hd, dim=-1)
            kp = kp.reshape(-1, K, heads, hd).transpose(1, 2); vp = vp.reshape(-1, K, heads, hd).transpose(1, 2)
            cos, sin = q.model.rotary_emb(kp, pos)
            c.update(kp * cos[:, None] + rotate(kp) * sin[:, None], vp, i)
        assert c.get_seq_length() == K
        return c

    cue = ids(qt, '\nTask: ')
    def score(query, prefixes, vectors=None):
        targ = ids(qt, query)
        buf = [ids(qt, p)[:256] + cue + targ for p in prefixes]; n = max(map(len, buf)); ks = 0 if vectors is None else K
        x = torch.zeros((len(buf), n), device=dev, dtype=torch.long)
        att = torch.zeros((len(buf), n + ks), device=dev, dtype=torch.long)
        for i, row in enumerate(buf):
            x[i, :len(row)] = torch.tensor(row, device=dev); att[i, :ks + len(row)] = 1
        result = q.model(input_ids=x, attention_mask=att, past_key_values=cache(vectors), use_cache=False)
        last = len(targ)
        qh = torch.stack([result.last_hidden_state[i, len(row) - last - 1:len(row) - 1] for i, row in enumerate(buf)])
        nll = -torch.log_softmax(q.lm_head(qh).float(), -1).gather(-1, torch.tensor(targ, device=dev)[None, :, None].expand(len(buf), -1, -1)).mean(1)
        assert torch.isfinite(nll).all()
        return nll.reshape(-1).cpu().tolist()

    # ---- bridges -------------------------------------------------------------------------------
    t0 = time.perf_counter()
    Xt, Yt = gather(list(calibration(CAL, SEED_ORIG + 1)))
    template = fit(Xt, Yt, 1.0)
    Xh, Yh = gather(list(calibration(32, SEED_FRESH)))            # unseen template passages, for fit quality only

    saved = json.loads((ROOT / 'mbpp-stripped.json').read_bytes())
    self_saved = {r['id']: r for r in json.loads((ROOT / 'self-cache-diagnostic.json').read_text())['rows']}
    original = json.loads((ROOT / 'mbpp.json').read_text()); usable = []
    for r in original:
        try:
            code = strip(r['code'])
            if not (K <= len(ids(st, code)) <= 256 and len(r['prompt']) >= 20): continue
            usable.append((r['task_id'], r['prompt'], code))
        except (SyntaxError, ValueError): continue

    def draw_sets(rng, n):
        sets, wrongs = [], []
        for j in range(n):
            cs = [j, *rng.sample([i for i in range(n) if i != j], CHOICES - 1)]; rng.shuffle(cs)
            jitter = list(range(len(cs))); rng.shuffle(jitter)
            for ii in range(len(cs)):
                if jitter[ii] == ii:
                    jj = (ii + 1) % len(cs); jitter[ii], jitter[jj] = jitter[jj], jitter[ii]
            assert all(ii != jj for ii, jj in enumerate(jitter))
            sets.append(cs); wrongs.append(jitter)
        return sets, wrongs

    # replay the original draw so the saved shuffled lanes can be gated and their derangement recorded
    rng = random.Random(SEED_ORIG); orig = rng.sample(usable, 48); orig_sets, orig_wrong = draw_sets(rng, 48)
    assert [t[0] for t in orig] == [e['id'] for e in saved['examples']]
    assert all([orig[i][0] for i in cs] == e['candidates'] for cs, e in zip(orig_sets, saved['examples']))
    used = {t[0] for t in orig}
    rest = [t for t in usable if t[0] not in used]; random.Random(SEED_FRESH).shuffle(rest)
    cal_code, fresh = rest[:CAL], rest[CAL:]
    fresh_sets, fresh_wrong = draw_sets(random.Random(SEED_FRESH + 1), len(fresh))

    Xc, Yc = gather([t[2] for t in cal_code])
    fit_rows, held = list(range(72)), list(range(72, CAL))
    def r2(maps, X, Y, rows=None):
        """Per-layer R2 of the bridge against its own intercept, on the given passages."""
        out = []
        for (mu, sd, ym, w), x, y in zip(maps, X, Y):
            x = torch.cat(x if rows is None else [x[i] for i in rows]); y = torch.cat(y if rows is None else [y[i] for i in rows])
            out.append(1 - float(((((x - mu) / sd) @ w + ym - y) ** 2).sum() / ((y - ym) ** 2).sum()))
        return out
    lam_scores = {lam: float(np.mean(r2(fit(Xc, Yc, lam, fit_rows), Xc, Yc, held))) for lam in LAMBDAS}
    lam = max(lam_scores, key=lam_scores.get)
    code_bridge = fit(Xc, Yc, lam)
    self_mean = [torch.stack(y).mean(0) for y in Yc]              # [K, 512] per layer
    intercept = [m[2].expand(K, -1).clone() for m in template]
    print('bridges ready', round(time.perf_counter() - t0, 1), 's; code-bridge lambda', lam, lam_scores, flush=True)

    # ---- encode a pool -------------------------------------------------------------------------
    def encode(tasks, texts=None):
        enc = []
        for n, (tid, p, code) in enumerate(tasks):
            ss = sender_states(code)
            enc.append(dict(text=texts[tid] if texts else english(code), template=translate(template, ss),
                            code=translate(code_bridge, ss), own=own_kv(code)))
            if n % 40 == 0: print('encoded', n, '/', len(tasks), flush=True)
        return enc

    def evaluate(tasks, enc, sets, wrongs):
        rows = []
        for j, (tid, p, code) in enumerate(tasks):
            cs, jit = sets[j], wrongs[j]; en = [enc[i]['text'] for i in cs]; blank = [''] * len(cs)
            vt = [enc[i]['template'] for i in cs]; vc = [enc[i]['code'] for i in cs]
            wt = [vt[i] for i in jit]; wc = [vc[i] for i in jit]
            sc = dict(empty=score(p, ['']), raw=score(p, [tasks[i][2] for i in cs]), english=score(p, en),
                      self_kv=score(p, blank, [enc[i]['own'] for i in cs]),
                      vector=score(p, blank, vt), shuffled_vector=score(p, blank, wt),
                      hybrid=score(p, en, vt), english_shuffled_vectors=score(p, en, wt),
                      vector_code=score(p, blank, vc), shuffled_vector_code=score(p, blank, wc),
                      intercept=score(p, [''], [intercept]), self_mean=score(p, [''], [self_mean]))
            rows.append(dict(id=tid, candidates=[tasks[i][0] for i in cs], gold=cs.index(j), derangement=jit, scores=sc))
            if j % 40 == 0: print('scored', j, '/', len(tasks), flush=True)
        return rows

    RANKED = ['raw', 'english', 'self_kv', 'vector', 'shuffled_vector', 'hybrid', 'english_shuffled_vectors', 'vector_code', 'shuffled_vector_code']
    def summarize(rows):
        n = len(rows); out = {}
        rank = lambda r, m: sorted(range(CHOICES), key=lambda i: (r['scores'][m][i], i)).index(r['gold']) + 1
        hit = {m: [rank(r, m) == 1 for r in rows] for m in RANKED}
        for m in RANKED:
            e = [r['scores']['empty'][0] for r in rows]
            g = [r['scores'][m][r['gold']] - b for r, b in zip(rows, e)]
            ng = [float(np.mean([x for i, x in enumerate(r['scores'][m]) if i != r['gold']])) - b for r, b in zip(rows, e)]
            pos, neg = sum(x > 0 for x in g), sum(x < 0 for x in g); k = sum(hit[m])
            out[m] = dict(hits=k, n=n, top1=boot(hit[m]), p_above_chance=binom_ge(k, n, 1 / CHOICES),
                          mrr=float(np.mean([1 / rank(r, m) for r in rows])),
                          gold_minus_empty=boot(g), tasks_gold_worse_than_empty=pos, tasks_gold_better_than_empty=neg,
                          sign_test_p=sign_p(pos, neg), nongold_minus_empty=boot(ng),
                          nongold_minus_gold=boot([a - b for a, b in zip(ng, g)]))
        for m in ['intercept', 'self_mean']:
            d = [r['scores'][m][0] - r['scores']['empty'][0] for r in rows]
            out[m] = dict(n=n, minus_empty=boot(d), tasks_worse_than_empty=sum(x > 0 for x in d))
        def mcnemar(a, b):
            x = sum(p and not q_ for p, q_ in zip(hit[a], hit[b])); y = sum(q_ and not p for p, q_ in zip(hit[a], hit[b]))
            return {a + '_only': x, b + '_only': y, 'p': sign_p(x, y)}
        out['contrasts'] = dict(
            vector_gold_minus_intercept=boot([r['scores']['vector'][r['gold']] - r['scores']['intercept'][0] for r in rows]),
            vector_code_gold_minus_self_mean=boot([r['scores']['vector_code'][r['gold']] - r['scores']['self_mean'][0] for r in rows]),
            self_kv_gold_minus_self_mean=boot([r['scores']['self_kv'][r['gold']] - r['scores']['self_mean'][0] for r in rows]),
            english_vs_hybrid=mcnemar('english', 'hybrid'), hybrid_vs_english_shuffled=mcnemar('hybrid', 'english_shuffled_vectors'),
            vector_vs_shuffled=mcnemar('vector', 'shuffled_vector'), vector_code_vs_shuffled=mcnemar('vector_code', 'shuffled_vector_code'),
            vector_code_vs_vector=mcnemar('vector_code', 'vector'), self_kv_vs_vector_code=mcnemar('self_kv', 'vector_code'))
        return out

    def bridge_fit(enc, key, base):
        """Predicted versus Qwen's own pooled K/V on these candidates, per layer and overall."""
        n = len(enc); per = []; P_all, O_all = [], []
        for i in range(nc):
            P = torch.stack([e[key][i] for e in enc]).reshape(n, -1); O = torch.stack([e['own'][i] for e in enc]).reshape(n, -1)
            B = base[i].expand(K, -1).reshape(1, -1)
            m = O.mean(0, keepdim=True); Pc, Oc = P - m, O - m
            sim = torch.nn.functional.normalize(Pc, dim=1) @ torch.nn.functional.normalize(Oc, dim=1).T
            per.append(dict(r2_vs_intercept=1 - float(((P - O) ** 2).sum() / ((B - O) ** 2).sum()),
                            cosine=float(torch.nn.functional.cosine_similarity(P, O, dim=1).mean()),
                            centered_cosine=float(sim.diag().mean()),
                            norm_ratio=float(P.square().mean().sqrt() / O.square().mean().sqrt()),
                            nearest_own_top1=float((sim.argmax(1) == torch.arange(n)).float().mean())))
            P_all.append(torch.nn.functional.normalize(Pc, dim=1)); O_all.append(torch.nn.functional.normalize(Oc, dim=1))
        sim = torch.cat(P_all, 1) @ torch.cat(O_all, 1).T
        mean = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        return dict(mean_over_layers=mean, all_layers_nearest_own_top1=float((sim.argmax(1) == torch.arange(n)).float().mean()),
                    chance=1 / n, per_layer=per)

    # ---- gate: reproduce the saved numbers before trusting any new lane --------------------------
    saved_text = {cid: t for e in saved['examples'] for cid, t in zip(e['candidates'], e['english'])}
    enc_o = encode(orig, saved_text); rows_o = evaluate(orig, enc_o, orig_sets, orig_wrong)
    gate = {}
    for m in ['empty', 'raw', 'english', 'vector', 'shuffled_vector', 'hybrid', 'english_shuffled_vectors']:
        gate[m] = max(abs(a - b) for r, e in zip(rows_o, saved['examples']) for a, b in zip(r['scores'][m], e['scores'][m][:len(r['scores'][m])]))
    gate['self_kv'] = max(abs(a - b) for r in rows_o for a, b in zip(r['scores']['self_kv'], self_saved[r['id']]['scores']))
    print('gate: max |score - saved| per lane', gate, flush=True)
    out = dict(design=DESIGN, device=str(dev), dtype=str(dt), torch=torch.__version__,
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               baseline_sha256=hashlib.sha256((ROOT / 'mbpp-stripped.json').read_bytes()).hexdigest(),
               benchmark_sha256=hashlib.sha256((ROOT / 'mbpp.json').read_bytes()).hexdigest(),
               seeds=dict(original=SEED_ORIG, fresh=SEED_FRESH), gate_max_abs_diff=gate, gate_passed=max(gate.values()) < 2e-3)
    target = HERE / 'confirm.json'
    if not out['gate_passed']:
        out['status'] = 'not run: the reimplementation does not reproduce the saved scores'
        target.write_text(json.dumps(out, indent=2)); print(out['status']); return

    enc_f = encode(fresh); rows_f = evaluate(fresh, enc_f, fresh_sets, fresh_wrong)
    out.update(status='complete', code_bridge_lambda=lam, code_bridge_lambda_heldout_r2=lam_scores,
               sizes=dict(usable=len(usable), orig48=len(orig), calibration_code=len(cal_code), fresh=len(fresh)),
               calibration_code_ids=[t[0] for t in cal_code],
               bridge_fit=dict(
                   template_on_unseen_templates=dict(mean_r2_vs_intercept=float(np.mean(r2(template, Xh, Yh)))),
                   template_on_calibration_code=dict(mean_r2_vs_intercept=float(np.mean(r2(template, Xc, Yc)))),
                   code_on_heldout_calibration_code=dict(mean_r2_vs_intercept=lam_scores[lam]),
                   template_on_fresh=bridge_fit(enc_f, 'template', [m[2] for m in template]),
                   code_on_fresh=bridge_fit(enc_f, 'code', [m[2] for m in code_bridge]),
                   template_on_orig48=bridge_fit(enc_o, 'template', [m[2] for m in template]),
                   code_on_orig48=bridge_fit(enc_o, 'code', [m[2] for m in code_bridge])),
               fresh=summarize(rows_f), orig48=summarize(rows_o),
               english={'fresh': {t[0]: e['text'] for t, e in zip(fresh, enc_f)}},
               examples=dict(fresh=rows_f, orig48=rows_o), elapsed_s=time.perf_counter() - t0)
    tmp = target.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=2)); tmp.replace(target)
    for pool_name in ['fresh', 'orig48']:
        print(pool_name, {m: (v['hits'], v['n']) for m, v in out[pool_name].items() if 'hits' in v}, flush=True)


if __name__ == '__main__':
    main()
