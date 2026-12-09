"""Follow-up to confirm.py, chosen AFTER its results were seen. Not pre-stated.

confirm.py changed two things at once between the template bridge and the code
bridge: the calibration text and the ridge penalty. This fills in the 2 x 2 on the
same fresh sets, and asks the article's hybrid question again with the bridge that
works: does the summary plus the right code-bridge cache beat the summary alone?
Two more lanes ask whether any eight-slot cache in front of the summary hurts:
the summary after Qwen's own pooled cache for that program, and after Qwen's
content-free average cache.
The code-bridge lane is recomputed here and must match confirm.json exactly.
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from run import load, pool, strip, calibration, rotate, hid, ridges, ids  # noqa: E402
from confirm import SEED_ORIG, K, CHOICES, CAL, boot, binom_ge, sign_p  # noqa: E402


@torch.inference_mode()
def main():
    t0 = time.perf_counter(); torch.set_num_threads(4); torch.manual_seed(SEED_ORIG)
    raw = (HERE / 'confirm.json').read_bytes(); prior = json.loads(raw); assert prior['status'] == 'complete'
    dev = torch.device(prior['device']); dt = torch.float16 if dev.type == 'mps' else torch.float32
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

    def translate(maps, states):
        return [((x - mu) / sd) @ w + ym for x, (mu, sd, ym, w) in zip(states, maps)]

    def cache(vectors):
        c = DynamicCache(config=q.config); pos = torch.arange(K, device=dev).reshape(1, K)
        for i in range(nc):
            v = torch.stack([x[i] for x in vectors]).to(dev, dt); kp, vp = v.split(heads * hd, dim=-1)
            kp = kp.reshape(-1, K, heads, hd).transpose(1, 2); vp = vp.reshape(-1, K, heads, hd).transpose(1, 2)
            cos, sin = q.model.rotary_emb(kp, pos)
            c.update(kp * cos[:, None] + rotate(kp) * sin[:, None], vp, i)
        return c

    cue = ids(qt, '\nTask: ')
    def score(query, prefixes, vectors):
        targ = ids(qt, query)
        buf = [ids(qt, p)[:256] + cue + targ for p in prefixes]; n = max(map(len, buf))
        x = torch.zeros((len(buf), n), device=dev, dtype=torch.long)
        att = torch.zeros((len(buf), n + K), device=dev, dtype=torch.long)
        for i, row in enumerate(buf):
            x[i, :len(row)] = torch.tensor(row, device=dev); att[i, :K + len(row)] = 1
        result = q.model(input_ids=x, attention_mask=att, past_key_values=cache(vectors), use_cache=False)
        last = len(targ)
        qh = torch.stack([result.last_hidden_state[i, len(row) - last - 1:len(row) - 1] for i, row in enumerate(buf)])
        nll = -torch.log_softmax(q.lm_head(qh).float(), -1).gather(-1, torch.tensor(targ, device=dev)[None, :, None].expand(len(buf), -1, -1)).mean(1)
        return nll.reshape(-1).cpu().tolist()

    tasks = {r['task_id']: (r['prompt'], strip(r['code'])) for r in json.loads((ROOT / 'mbpp.json').read_text()) if r['task_id'] in
             set(prior['calibration_code_ids']) | {e['id'] for e in prior['examples']['fresh']}}
    Xt, Yt = gather(list(calibration(CAL, SEED_ORIG + 1)))
    Xc, Yc = gather([tasks[i][1] for i in prior['calibration_code_ids']])
    fitted = lambda X, Y, lam: [ridges(torch.cat(x), torch.cat(y), lam) for x, y in zip(X, Y)]
    bridges = {'template_lam1': fitted(Xt, Yt, 1.0), 'template_lam100': fitted(Xt, Yt, 100.0),
               'code_lam1': fitted(Xc, Yc, 1.0), 'code_lam100': fitted(Xc, Yc, 100.0)}

    rows = prior['examples']['fresh']; text = prior['english']['fresh']; enc = {}
    for n, e in enumerate(rows):
        ss = sender_states(tasks[e['id']][1])
        enc[e['id']] = dict(own=own_kv(tasks[e['id']][1]), **{b: translate(m, ss) for b, m in bridges.items()})
        if n % 40 == 0: print('encoded', n, flush=True)
    fit = {}
    for b, maps in bridges.items():
        per = []
        for i in range(nc):
            P = torch.stack([enc[e['id']][b][i] for e in rows]); O = torch.stack([enc[e['id']]['own'][i] for e in rows])
            per.append(1 - float(((P - O) ** 2).sum() / ((maps[i][2] - O) ** 2).sum()))
        fit[b] = float(np.mean(per))
    print('mean R2 against the intercept on fresh candidates', fit, flush=True)

    self_mean = [torch.stack(y).mean(0) for y in Yc]
    LANES = ['vector_template_lam100', 'vector_code_lam1', 'vector_code_lam100', 'hybrid_code', 'english_shuffled_code', 'english_own_cache', 'english_average_cache']
    out_rows = []
    for n, e in enumerate(rows):
        p = tasks[e['id']][0]; cs = e['candidates']; jit = e['derangement']; blank = [''] * len(cs); en = [text[str(c)] for c in cs]
        good = [enc[c]['code_lam100'] for c in cs]
        sc = dict(vector_template_lam100=score(p, blank, [enc[c]['template_lam100'] for c in cs]),
                  vector_code_lam1=score(p, blank, [enc[c]['code_lam1'] for c in cs]),
                  vector_code_lam100=score(p, blank, good),
                  hybrid_code=score(p, en, good), english_shuffled_code=score(p, en, [good[i] for i in jit]),
                  english_own_cache=score(p, en, [enc[c]['own'] for c in cs]), english_average_cache=score(p, en, [self_mean] * len(cs)))
        out_rows.append(dict(id=e['id'], gold=e['gold'], scores=sc))
        if n % 40 == 0: print('scored', n, flush=True)
    recheck = max(abs(a - b) for r, e in zip(out_rows, rows) for a, b in zip(r['scores']['vector_code_lam100'], e['scores']['vector_code']))
    rank = lambda sc, g: sorted(range(CHOICES), key=lambda i: (sc[i], i)).index(g) + 1
    hit = {m: [rank(r['scores'][m], r['gold']) == 1 for r in out_rows] for m in LANES}
    hit['english'] = [rank(e['scores']['english'], e['gold']) == 1 for e in rows]
    n = len(rows); stats = {}
    for m in LANES:
        g = [r['scores'][m][r['gold']] - e['scores']['empty'][0] for r, e in zip(out_rows, rows)]
        stats[m] = dict(hits=sum(hit[m]), n=n, top1=boot(hit[m]), p_above_chance=binom_ge(sum(hit[m]), n, 1 / CHOICES),
                        mrr=float(np.mean([1 / rank(r['scores'][m], r['gold']) for r in out_rows])), gold_minus_empty=boot(g))
    def mcnemar(a, b):
        x = sum(u and not v for u, v in zip(hit[a], hit[b])); y = sum(v and not u for u, v in zip(hit[a], hit[b]))
        return {a + '_only': x, b + '_only': y, 'p': sign_p(x, y)}
    out = dict(note="Follow-up chosen after confirm.json was seen; exploratory. Same fresh sets, summaries and derangements.",
               prior_sha256=hashlib.sha256(raw).hexdigest(), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               recheck_max_abs_diff_vector_code=recheck, mean_r2_vs_intercept_on_fresh=fit, english_hits=sum(hit['english']), stats=stats,
               contrasts=dict(hybrid_code_vs_english=mcnemar('hybrid_code', 'english'),
                              hybrid_code_vs_english_shuffled_code=mcnemar('hybrid_code', 'english_shuffled_code'),
                              english_own_cache_vs_english=mcnemar('english_own_cache', 'english'),
                              english_average_cache_vs_english=mcnemar('english_average_cache', 'english'),
                              english_own_cache_vs_hybrid_code=mcnemar('english_own_cache', 'hybrid_code'),
                              code_lam100_vs_code_lam1=mcnemar('vector_code_lam100', 'vector_code_lam1'),
                              code_lam1_vs_template_lam100=mcnemar('vector_code_lam1', 'vector_template_lam100')),
               examples=out_rows, elapsed_s=time.perf_counter() - t0)
    (HERE / 'followup.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != 'examples'}, indent=1))


if __name__ == '__main__':
    main()
