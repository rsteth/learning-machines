"""Can a small trained adapter teach the frozen receiver to read a blend?

fork.py found that frozen Qwen reads a blend of two node embeddings as its heavier
ingredient, and that two names plus a yes/no question (two passes) beat every vector.
Here the receiver's weights stay frozen and a small adapter is trained through it:
a few soft prompt tokens placed before the receiver's dictionary, and the table of
eight node embeddings that renders a packet into the key slot.

The text list gets exactly the same treatment (same trainable parts, same data, same
steps), because otherwise a win would show what training does, not what a vector does.

DESIGN was fixed before any test map was scored. Training and dev maps come from new
seeds and are checked to be disjoint from the test maps, which are the ones saved by
fork.py in results.json so that every number is comparable with that run.
"""
import copy, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from run import load  # noqa: E402
import fork  # noqa: E402
from fork import LABELS, CELLS, WEIGHTS, onehot2, pick, value, target, as_json  # noqa: E402

SEEDS = dict(train=9101, dev=9202, torch=9303)
STEPS, BATCH, EVAL_EVERY, LR, CLIP = 400, 8, 80, 5e-4, 1.0
INIT_TEXT = " If two keys are given, use the first one that is in the dictionary."
LANES = ['soft', 'soft_rerendered', 'list']
DESIGN = {
    "frozen": "every weight of Qwen2.5-1.5B. Trained: soft prompt tokens (initialised from the embeddings of "
              + repr(INIT_TEXT) + ") placed between the worked examples and the receiver's dictionary, and a copy of the "
              "eight node embeddings used to render the key slot.",
    "lanes": {
        "soft": "one position: the packet's weights times the trained node table. Primary lane",
        "soft_rerendered": "one position: the same, plus a small network on the log of the weights, so the adapter may "
                           "re-render the packet instead of taking the blend as given. Secondary",
        "list": "the two top names as text ('X or Y', heavier first) drawn from the same trained table, same soft prompt. "
                "The fair comparison: a short list given the same training",
    },
    "training": f"{STEPS} steps of {BATCH} generated maps, Adam at {LR}, loss on the eight-way answer. Cells drawn evenly "
                "from both / x_only / y_only. Weights are lopsided on purpose: the runner-up gets 0.5*u^2 for uniform u "
                "(median 12.5%), since real senders give it about 7%; up to 5% of the mass is scattered over other nodes. "
                "The target is the value of the heaviest candidate that is a key.",
    "selection": f"checkpoint every {EVAL_EVERY} steps, chosen on dev maps from a new seed. Test maps are scored once.",
    "tests": "fork.py's saved stage A maps (64 per cell, full weight grid) and stage B pairs (96, the senders' own packets).",
    "bars": "re-scored here in float32 on the same maps: one symbol, single-pass list, two-pass list (check, then look "
            "up), untrained soft packet, untrained even blend of the top two, and the ceiling.",
    "primary": "stage B with Qwen sending: trained soft, one position and one pass, against the two-pass list (90 of 96 "
               "in fork.py) and against the trained list.",
    "what_counts": [
        "If trained soft reaches the two-pass list, a trained receiver can do in one position and one pass what took two.",
        "If the trained list does as well as trained soft, a short list was enough and training was what mattered.",
        "If trained soft stays near the untrained even blend (68) or the single symbol (49), a soft prompt cannot teach "
        "this receiver to read a blend.",
        "Stage A shows whether the trained receiver recovers a usable node that holds only 10% of the weight.",
    ],
    "budget": "A training step takes about 1.4 s at this batch size in float32 on this Mac, which set the number of steps. "
              "A trained single-symbol lane was dropped to save time: it carries no second candidate, so training cannot "
              "lift it past the untrained single symbol where the first choice is not a key.",
    "limits": "The adapter is trained on this one task and these eight names; it is a task-specific prompt, not a general "
              "ability to read vectors. One seed.",
}


def layers_of(cache):
    if hasattr(cache, 'layers'): return [(l.keys, l.values) for l in cache.layers]
    return [(cache[i][0], cache[i][1]) for i in range(len(cache))]


class Receiver32:
    """Frozen Qwen in float32, with the fixed worked examples cached once."""
    def __init__(self, kind):
        torch.set_num_threads(4)
        self.dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.tok, self.q = load('receiver', self.dev, torch.float32); self.E = self.q.get_input_embeddings()
        self.ix = torch.tensor([self.one(c) for c in LABELS], device=self.dev)
        with torch.no_grad():
            self.lex = self.E(self.ix).clone()
            self.join = self.E(self.ids(fork.TEMPLATES[kind][1])).clone()
            assert self.join.shape[0] == 1, 'the list joiner must be one token'
            self.suffix = self.E(self.ids("\nValue:")).clone()
            self.head_text = fork.TEMPLATES[kind][0]
            out = self.q.model(input_ids=self.ids(self.head_text)[None], use_cache=True)
            self.head_kv = [(k.detach(), v.detach()) for k, v in layers_of(out.past_key_values)]
        probe = "Dictionary: " + as_json([('A', 'B'), ('C', 'D')]) + "\nKey:"
        assert self.ids(self.head_text).tolist() + self.ids(probe).tolist() == self.ids(self.head_text + probe).tolist()

    def one(self, c):
        r = self.tok.encode(" " + c, add_special_tokens=False); assert len(r) == 1; return r[0]

    def ids(self, s): return torch.tensor(self.tok.encode(s, add_special_tokens=False), device=self.dev)

    def answer(self, embeds):
        """embeds [B, L, d] continue after the cached worked examples. Returns eight-way logits."""
        B = embeds.shape[0]; c = DynamicCache(config=self.q.config)
        for i, (k, v) in enumerate(self.head_kv): c.update(k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1), i)
        h = self.q.model(inputs_embeds=embeds, past_key_values=c, use_cache=False).last_hidden_state[:, -1]
        return self.q.lm_head(h).index_select(1, self.ix)

    @torch.no_grad()
    def member(self, edges, node):
        yes, no = (self.tok.encode(w, add_special_tokens=False)[0] for w in (' yes', ' no'))
        x = self.ids(fork.MEMBER_HEAD + "Dictionary: " + as_json(edges) + "\nKey: " + node + "\nAnswer:")[None]
        l = self.q.lm_head(self.q.model(input_ids=x, use_cache=False).last_hidden_state[:, -1])[0]
        return bool(l[yes] > l[no])


class Adapter(torch.nn.Module):
    def __init__(self, rx, lane, trained=True):
        super().__init__(); self.lane = lane; d = rx.lex.shape[1]
        self.prefix = torch.nn.Parameter(rx.E(rx.ids(INIT_TEXT)).detach().clone()) if trained else None
        self.table = torch.nn.Parameter(rx.lex.clone(), requires_grad=trained)
        self.extra = None
        if lane == 'soft_rerendered':
            self.extra = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.GELU(), torch.nn.Linear(64, d))
            torch.nn.init.zeros_(self.extra[2].weight); torch.nn.init.zeros_(self.extra[2].bias)   # starts as the plain blend
            self.extra.to(rx.dev); self.scale = float(rx.lex.pow(2).mean().sqrt())

    def slot(self, rx, p, first, second):
        if self.lane in ('soft', 'soft_rerendered'):
            v = p @ self.table
            if self.extra is not None: v = v + self.scale * self.extra(torch.log(p + 1e-3))   # kept at embedding scale
            return v[:, None]
        if self.lane == 'list':
            return torch.stack([self.table[first], rx.join[0].expand(len(first), -1), self.table[second]], 1)
        return self.table[first][:, None]

    def forward(self, rx, trials):
        """trials: dicts with edges, p (eight weights), first, second (node names). Same-length dictionaries only."""
        B = len(trials); dic = [rx.ids("Dictionary: " + as_json(t['edges']) + "\nKey:") for t in trials]
        assert len({len(x) for x in dic}) == 1
        p = torch.tensor([t['p'] for t in trials], device=rx.dev, dtype=torch.float32)
        first = torch.tensor([LABELS.index(t['first']) for t in trials], device=rx.dev)
        second = torch.tensor([LABELS.index(t['second']) for t in trials], device=rx.dev)
        parts = [rx.E(torch.stack(dic)), self.slot(rx, p, first, second), rx.suffix[None].expand(B, -1, -1)]
        if self.prefix is not None: parts.insert(0, self.prefix[None].expand(B, -1, -1))
        return rx.answer(torch.cat(parts, 1))


def ranked(p): return sorted(LABELS, key=lambda c: -p[LABELS.index(c)])
def trial(m, p, gold): r = ranked(p); return dict(edges=m['edges'], p=p, first=r[0], second=r[1], gold=gold)
def signature(m): return (m['x'], m['y'], tuple(sorted(m['edges'])))


def sample(rng, taken):
    while True:
        m = fork.receiver_map(rng, rng.choice(CELLS))
        if signature(m) not in taken: break
    runner = 0.5 * rng.random() ** 2; heavy_x = rng.random() < 0.5
    w = 1 - runner if heavy_x else runner
    p = np.array(onehot2(m['x'], m['y'], w)); eps = rng.uniform(0, 0.05)
    noise = np.array([rng.random() for _ in range(8)]); p = (1 - eps) * p + eps * noise / noise.sum()
    return trial(m, p.tolist(), target(m, (m['x'], m['y']) if heavy_x else (m['y'], m['x'])))


@torch.no_grad()
def picks(rx, adapter, trials, batch=32):
    out = []
    for i in range(0, len(trials), batch):
        out += [LABELS[k] for k in adapter(rx, trials[i:i + batch]).argmax(1).tolist()]
    return out


def stage_a_trials(maps):
    """fork.py's saved stage A maps -> {cell: {w: trials}} with the gold answer for that weight."""
    out = {}
    for cell, mm in maps.items():
        out[cell] = {}
        for w in WEIGHTS:
            order = lambda m: (m['x'], m['y']) if w >= 0.5 else (m['y'], m['x'])
            out[cell][str(w)] = [dict(edges=[tuple(e) for e in m['edges']], p=onehot2(m['x'], m['y'], w), first=order(m)[0],
                                      second=order(m)[1], gold=target(dict(m, edges=[tuple(e) for e in m['edges']]), order(m)),
                                      x_value=value(m, m['x']), y_value=value(m, m['y'])) for m in mm]
    return out


def score_a(rx, adapter, a_trials):
    res = {}
    for cell, by_w in a_trials.items():
        res[cell] = {}
        for w, tt in by_w.items():
            got = picks(rx, adapter, tt)
            res[cell][w] = dict(correct=sum(g == t['gold'] for g, t in zip(got, tt)), n=len(tt),
                                answers_x=sum(g == t['x_value'] for g, t in zip(got, tt)),
                                answers_y=sum(g == t['y_value'] for g, t in zip(got, tt)))
    return res


def score_b(rx, adapter, b, who, payload=None):
    """Stage B with the senders' saved packets. payload overrides the packet (for the untrained bars)."""
    s = b['senders'][who]; maps = [dict(m, edges=[tuple(e) for e in m['edges']]) for m in b['receiver_maps']]
    tt = []; top_valid = []
    for m, sm, v, p, g in zip(maps, b['sender_maps'], b['valid_index'], s['packets'], b['gold']):
        t = trial(m, p, g); top_valid.append(t['first'] == sm['candidates'][v])
        if payload: t = payload(t, sm['candidates'][v])
        tt.append(t)
    got = picks(rx, adapter, tt); ok = [g == t['gold'] for g, t in zip(got, tt)]
    return dict(correct=sum(ok), n=len(ok), when_sender_top1_valid=[sum(o for o, t in zip(ok, top_valid) if t), sum(top_valid)],
                when_sender_top1_not_valid=[sum(o for o, t in zip(ok, top_valid) if not t), len(ok) - sum(top_valid)], hits=ok, picks=got)


def main():
    smoke = '--smoke' in sys.argv; t0 = time.perf_counter()
    raw = (HERE / 'results.json').read_bytes(); prior = json.loads(raw); assert prior['status'] == 'complete'
    rx = Receiver32(prior['template']); b = prior['stage_b']
    a_trials = stage_a_trials(prior['stage_a']['maps'])
    taken = {signature(dict(m, edges=[tuple(e) for e in m['edges']])) for mm in prior['stage_a']['maps'].values() for m in mm}
    taken |= {signature(dict(m, edges=[tuple(e) for e in m['edges']])) for m in b['receiver_maps']}

    # ---- untrained bars, re-scored in float32 on the saved maps ------------------------------------
    plain = {lane: Adapter(rx, lane, trained=False) for lane in ['soft', 'list', 'hard']}
    bars = {}
    for who in ['qwen', 'smol']:
        d = {'hard': score_b(rx, plain['hard'], b, who), 'list': score_b(rx, plain['list'], b, who), 'soft': score_b(rx, plain['soft'], b, who),
             'soft_top2_equal': score_b(rx, plain['soft'], b, who, lambda t, ok: dict(t, p=onehot2(t['first'], t['second'], 0.5))),
             'oracle': score_b(rx, plain['hard'], b, who, lambda t, ok: dict(t, first=ok)),
             'second': score_b(rx, plain['hard'], b, who, lambda t, ok: dict(t, first=t['second']))}
        maps = [[tuple(e) for e in m['edges']] for m in b['receiver_maps']]
        firsts = [ranked(p)[0] for p in b['senders'][who]['packets']]
        said = [rx.member(e, f) for e, f in zip(maps, firsts)]
        got = [a if k else c for k, a, c in zip(said, d['hard']['picks'], d['second']['picks'])]
        ok = [g == gold for g, gold in zip(got, b['gold'])]
        d['list2pass'] = dict(correct=sum(ok), n=len(ok), hits=ok)
        del d['second']
        d['fork_float16'] = {k: v['correct'] for k, v in b['senders'][who]['lanes'].items()}
        bars[who] = d
    print('bars (float32)', {w: {k: v['correct'] for k, v in d.items() if k != 'fork_float16'} for w, d in bars.items()}, flush=True)
    print('bars (fork.py, float16)', {w: d['fork_float16'] for w, d in bars.items()}, flush=True)

    # ---- dev maps -------------------------------------------------------------------------------
    rng = random.Random(SEEDS['dev']); dev = []
    for cell in CELLS:
        for _ in range(4 if smoke else 12):
            while True:
                m = fork.receiver_map(rng, cell)
                if signature(m) not in taken: break
            taken.add(signature(m))
            for heavy in (0.55, 0.75, 0.93):
                for w in (heavy, 1 - heavy):
                    order = (m['x'], m['y']) if w >= 0.5 else (m['y'], m['x'])
                    dev.append(trial(m, onehot2(m['x'], m['y'], w), target(m, order)))

    # ---- train each lane ------------------------------------------------------------------------
    results = {}
    for lane in LANES:
        torch.manual_seed(SEEDS['torch']); rng = random.Random(SEEDS['train'])
        ad = Adapter(rx, lane); params = [p for p in ad.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=LR); curve = []; best = (-1, None, 0); t1 = time.perf_counter()
        steps = 6 if smoke else STEPS
        for step in range(1, steps + 1):
            batch = [sample(rng, taken) for _ in range(BATCH)]
            logits = ad(rx, batch); gold = torch.tensor([LABELS.index(t['gold']) for t in batch], device=rx.dev)
            loss = torch.nn.functional.cross_entropy(logits, gold)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, CLIP); opt.step()
            if step % (3 if smoke else EVAL_EVERY) == 0:
                acc = sum(g == t['gold'] for g, t in zip(picks(rx, ad, dev), dev)) / len(dev)
                curve.append(dict(step=step, loss=float(loss.detach()), dev_accuracy=acc))
                if acc > best[0]: best = (acc, copy.deepcopy(ad.state_dict()), step)
                print(lane, 'step', step, 'loss', round(float(loss.detach()), 3), 'dev', round(acc, 3), round(time.perf_counter() - t1), 's', flush=True)
        ad.load_state_dict(best[1])
        results[lane] = dict(curve=curve, chosen_step=best[2], dev_accuracy=best[0],
                             trainable_parameters=sum(p.numel() for p in params),
                             stage_a=score_a(rx, ad, a_trials),
                             stage_b={who: score_b(rx, ad, b, who) for who in ['qwen', 'smol']})
        print(lane, 'chosen step', best[2], 'dev', round(best[0], 3), 'stage B', {w: (v['correct'], v['when_sender_top1_not_valid']) for w, v in results[lane]['stage_b'].items()}, flush=True)

    out = dict(design=DESIGN, smoke=smoke, device=str(rx.dev), dtype='torch.float32', seeds=SEEDS, template=prior['template'],
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), prior_sha256=hashlib.sha256(raw).hexdigest(),
               untrained_stage_a=score_a(rx, plain['soft'], a_trials), bars=bars, trained=results, elapsed_s=time.perf_counter() - t0)
    target_file = HERE / ('adapter-smoke.json' if smoke else 'adapter.json')
    target_file.write_text(json.dumps(out, indent=2))
    print('wrote', target_file.name, round(out['elapsed_s']), 's')


if __name__ == '__main__':
    main()
