"""Two plausible checkpoints, and a clue only the receiver has.

The article's proposed next experiment. A sender is unsure between two nodes. The
receiver's own map settles it: sometimes only one of the two is a key there.
A sender that hands over one symbol cannot recover when it picked the node the
receiver has no use for. Does a soft packet (weights over the eight named nodes,
rendered as one mixed token embedding) keep both in play? And does it do anything
a short ordered list of candidates does not?

Stage A controls the weights by hand to measure the receiver alone. Stage B is end
to end: the sender's packet is its own next-token distribution over the eight node
tokens after reading a map in which the key has two entries. Nothing is fitted
anywhere, no label is typed into the sender, and no temperature is applied.

DESIGN was fixed after prompt development on the dev seeds and before any test map
was scored; what changed during development is recorded in it. Prompts are chosen on
dev maps only. If the text gate fails on the test maps, the soft lanes are not scored
and a no-run record is written.
"""
import hashlib, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from run import load  # noqa: E402

LABELS = 'ABCDEFGH'
SEEDS = dict(dev_a=7101, test_a=7202, dev_b=7303, test_b=7404)
N = dict(dev=24, test_a=64, test_b=96)
WEIGHTS = [0.02, 0.1, 0.25, 0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 0.9, 0.98]
GATE = 0.75
CELLS = ['both', 'x_only', 'y_only']
DESIGN = {
    "receiver_cells": {
        "both": "both candidates X and Y are keys in the receiver's dictionary; the right answer follows the heavier one",
        "x_only": "only X is a key; the right answer is its value whatever the weights say",
        "y_only": "only Y is a key",
    },
    "lanes": {
        "hard": "the heavier candidate as one token (three bits); one position, one receiver pass",
        "list": "both candidates as text in one pass, heavier first: 'X or Y'; three positions",
        "list2pass": "check, then look up: ask the receiver yes/no whether the first candidate is a key in its dictionary "
                     "(a separate fixed prompt); look up the first if yes, the second if no. Two receiver passes",
        "soft": "one position holding the weight-mixed embedding of the node tokens; one pass",
        "soft_normed": "stage A only: the same mix rescaled to the norm of a real node token",
        "soft_top2_equal": "stage B only: the sender's top two candidates mixed half and half, weights discarded; one position, one pass",
        "soft_rolled": "wrong-weights control: the same weights moved one coordinate along the lexicon",
        "floor": "content-free packet: uniform weights over the eight nodes",
        "oracle": "stage B only: the valid candidate as one token (ceiling)",
    },
    "stage_a": "weights set by hand: w on X and 1-w on Y for w in " + str(WEIGHTS) + ", same maps in every lane",
    "stage_b": "sender = Qwen or SmolLM2 reading its own dictionary, in which the key has two entries in shuffled order. "
               "Packet = the sender's softmax over the eight node tokens, untouched. Which of the two candidates is a "
               "key on the receiver's side is random and unknown to the sender.",
    "gate": "on the test maps, before any soft lane is scored: hard >= 75% where the heavier candidate is valid "
            "(both, x_only with X heavier, y_only with Y heavier), and list2pass >= 75% in all three cells in both orders.",
    "what_counts": [
        "Written before prompt development: soft beats one symbol if, where the heavier candidate is NOT a key, soft is at least 75% while hard sits at the floor.",
        "Written before prompt development: the weights do something if, in the both-valid cell, the share of answers following X rises monotonically with w and crosses one half between w=0.4 and w=0.6.",
        "Written before prompt development: with two candidates an ordered list already carries everything but magnitude, so soft can at best tie it. A tie means a short list was enough.",
        "Added after prompt development: graded use of the weights would show as a gradual curve in w. A step at one half means the receiver reads the mix as its heavier token and the magnitudes carry nothing beyond rank.",
    ],
    "development_notes": [
        "Six prompt wordings were tried on the 24-per-cell dev maps (seed dev_a). In every one the single-pass text list "
        "followed its first key and reached only 33-50% when that key was missing, so the single-pass list was dropped "
        "from the gate and a two-pass list was added as the text route that can actually use the receiver's map.",
        "A first two-pass rule, 'look up the second candidate if the receiver's top probability for the first is under "
        "0.5', also failed on dev (46-54%): asked for a key that is not in its dictionary, the receiver still answered "
        "with a median top probability of 0.66-0.71. It does not know that it does not know. A direct yes/no membership "
        "question was right 131 times in 144 on the dev maps, so the two-pass lane uses that. The lookup confidence "
        "for missing keys is reported.",
        "In every wording the soft mix followed the heavier candidate at w<=0.4 and w>=0.6 even when that candidate was "
        "not a key; only the even mix (w=0.5) let the receiver's map decide (13-22 of 24). The finer weights 0.45 and "
        "0.55, the norm-matched mix and the half-and-half top-two lane were added to pin this down.",
        "The original prediction that soft would recover a lone valid candidate at minority weight 0.25 was wrong on dev.",
    ],
    "predictions": [
        "Stage A: with unequal weights soft behaves like the hard token for the heavier candidate in every cell; the "
        "even mix recovers the lone valid candidate well above the floor; norm-matching does not change this.",
        "Stage A: list2pass passes the gate; the single-pass list fails when its first key is missing.",
        "Stage B: the senders' packets are lopsided, so soft equals hard; soft_top2_equal and list2pass recover part of "
        "the cases where the sender's first choice is not a key, as far as the sender's top two are the true pair.",
    ],
    "limits": "Eight single-token node names, one lookup, restricted eight-way readout, one receiver. Not autonomous reasoning.",
}


def entropy_bits(p): return float(-sum(x * math.log2(x) for x in p if x > 0))


def receiver_map(rng, cell, x=None, y=None):
    """Six keys out of eight nodes; distinct values; the candidates' values are never candidates."""
    if x is None:
        x, y = rng.sample(LABELS, 2)
    others = [n for n in LABELS if n not in (x, y)]; rng.shuffle(others)
    missing = others[:2] if cell == 'both' else [y if cell == 'x_only' else x, others[0]]
    keys = [n for n in LABELS if n not in missing]
    while True:
        vals = rng.sample(LABELS, len(keys)); d = dict(zip(keys, vals))
        if all(k != v for k, v in d.items()) and all(d.get(c) not in (x, y) for c in (x, y) if c in d): break
    edges = list(d.items()); rng.shuffle(edges)
    return dict(cell=cell, x=x, y=y, edges=edges)


def sender_map(rng):
    """The key appears twice, with two different values, in shuffled order among five ordinary entries."""
    nodes = list(LABELS); rng.shuffle(nodes); key, c1, c2 = nodes[:3]
    keys = rng.sample([n for n in LABELS if n != key], 5)
    while True:
        vals = rng.sample([n for n in LABELS if n not in (c1, c2)], 5)
        if all(k != v for k, v in zip(keys, vals)): break
    edges = [(key, c1), (key, c2), *zip(keys, vals)]; rng.shuffle(edges)
    first = next(v for k, v in edges if k == key)
    return dict(key=key, candidates=[c1, c2], first_listed=first, edges=edges)


def as_json(edges): return '{' + ','.join(f'"{k}":"{v}"' for k, v in edges) + '}'


_SHOTS = [('{"J":"U","K":"R","M":"T","P":"Q","S":"L","W":"N"}', 'K', 'R'),
          ('{"T":"M","L":"Z","Q":"J","R":"W","N":"K","U":"P"}', 'S or Q', 'J'),
          ('{"P":"K","Z":"S","J":"N","M":"U","W":"T","L":"R"}', 'W or J', 'T'),
          ('{"R":"Q","K":"Z","U":"L","N":"M","S":"W","T":"J"}', 'P or N', 'M'),
          ('{"M":"S","Q":"T","Z":"K","L":"P","J":"W","U":"R"}', 'L or N', 'P')]
_RULE = "Look up the value for the key. If two keys are given, use the first one that is in the dictionary.\n"
TEMPLATES = {   # name -> (text before the last dictionary, joiner used by the single-pass list lane)
    'rule': (_RULE + 'Dictionary: {"J":"U","K":"R"}\nKey: K\nValue: R\n\n'
             'Dictionary: {"J":"U","K":"R"}\nKey: M or J\nValue: U\n\n'
             'Dictionary: {"P":"T","L":"W"}\nKey: L or P\nValue: W\n\n', ' or'),
    'shots': (_RULE + ''.join(f"Dictionary: {d}\nKey: {k}\nValue: {v}\n\n" for d, k, v in _SHOTS), ' or'),
}


MEMBER_HEAD = ('Is the key in the dictionary? Answer yes or no.\n'
               'Dictionary: {"J":"U","K":"R","M":"T","P":"Q","S":"L","W":"N"}\nKey: P\nAnswer: yes\n\n'
               'Dictionary: {"T":"M","L":"Z","Q":"J","R":"W","N":"K","U":"P"}\nKey: S\nAnswer: no\n\n'
               'Dictionary: {"P":"K","Z":"S","J":"N","M":"U","W":"T","L":"R"}\nKey: K\nAnswer: no\n\n'
               'Dictionary: {"R":"Q","K":"Z","U":"L","N":"M","S":"W","T":"J"}\nKey: N\nAnswer: yes\n\n')


def receiver_template(kind, edges):
    """Same prompt in every lane; only what sits in the key slot changes."""
    return TEMPLATES[kind][0] + "Dictionary: " + as_json(edges) + "\nKey:", "\nValue:"


def sender_template(edges, key):
    return ('Look up the value for the key.\nDictionary: {"J":"U","K":"R"}\nKey: K\nValue: R\n\n'
            "Dictionary: " + as_json(edges) + "\nKey: " + key + "\nValue:")


class Lab:
    def __init__(self):
        torch.set_num_threads(4)
        self.dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.dt = torch.float16 if self.dev.type == 'mps' else torch.float32
        self.qt, self.q = load('receiver', self.dev, self.dt); self.st, self.s = load('sender', self.dev, self.dt)
        self.E = self.q.get_input_embeddings()
        self.ix = torch.tensor([self.one(self.qt, c) for c in LABELS], device=self.dev); self.lex = self.E(self.ix)
        self.sx = torch.tensor([self.one(self.st, c) for c in LABELS], device=self.dev)

    @staticmethod
    def one(tok, c):
        r = tok.encode(" " + c, add_special_tokens=False); assert len(r) == 1, (c, r); return r[0]

    def slot(self, kind, lane, payload):
        """Embeddings for the key slot. payload: node, [node, node], or eight weights."""
        if lane == 'hard': return self.E(torch.tensor([self.one(self.qt, payload)], device=self.dev))
        if lane == 'list':
            a, b = payload; join = self.qt.encode(TEMPLATES[kind][1], add_special_tokens=False)
            return self.E(torch.tensor([self.one(self.qt, a), *join, self.one(self.qt, b)], device=self.dev))
        v = torch.tensor(payload, device=self.dev, dtype=torch.float32) @ self.lex.float()
        if lane == 'soft_normed':                            # rescale the mix to the mean norm of a real node token
            v = v / v.norm() * self.lex.float().norm(dim=-1).mean()
        return v.to(self.dt)[None]

    @torch.inference_mode()
    def ask(self, kind, trials):
        """trials: (edges, lane, payload). Returns the receiver's eight-way probabilities per trial."""
        rows = []
        for edges, lane, payload in trials:
            a, b = receiver_template(kind, edges); enc = lambda s: torch.tensor(self.qt.encode(s, add_special_tokens=False), device=self.dev)
            rows.append(torch.cat([self.E(enc(a)), self.slot(kind, lane, payload), self.E(enc(b))]))
        groups = {}
        for i, r in enumerate(rows): groups.setdefault(len(r), []).append(i)
        out = {}
        for ii in groups.values():
            for j in range(0, len(ii), 16):
                jj = ii[j:j + 16]
                h = self.q.model(inputs_embeds=torch.stack([rows[i] for i in jj]), use_cache=False).last_hidden_state[:, -1]
                p = self.q.lm_head(h).float().index_select(1, self.ix).softmax(-1).cpu()
                for i, v in zip(jj, p): out[i] = v.tolist()
        return [out[i] for i in range(len(rows))]

    @torch.inference_mode()
    def member(self, trials):
        """trials: (edges, node). True where the receiver says the node is a key in its dictionary."""
        yn = [self.qt.encode(w, add_special_tokens=False) for w in (' yes', ' no')]; assert all(len(t) == 1 for t in yn)
        out = []
        for edges, node in trials:
            x = torch.tensor([self.qt.encode(MEMBER_HEAD + "Dictionary: " + as_json(edges) + "\nKey: " + node + "\nAnswer:", add_special_tokens=False)], device=self.dev)
            l = self.q.lm_head(self.q.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]).float()[0]
            out.append(bool(l[yn[0][0]] > l[yn[1][0]]))
        return out

    @torch.inference_mode()
    def send(self, who, maps):
        """The sender's own distribution over the eight node tokens. No probe, no temperature."""
        tok, model, idx = (self.qt, self.q, self.ix) if who == 'qwen' else (self.st, self.s, self.sx)
        out = []
        for m in maps:
            x = torch.tensor([tok.encode(sender_template(m['edges'], m['key']), add_special_tokens=False)], device=self.dev)
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
            out.append(model.lm_head(h).float().index_select(1, idx).softmax(-1)[0].cpu().tolist())
        return out


def onehot2(x, y, w):
    p = [0.0] * 8; p[LABELS.index(x)] = w; p[LABELS.index(y)] = 1 - w; return p
def pick(p): return LABELS[max(range(8), key=lambda i: p[i])]
def value(m, node): return dict(m['edges']).get(node)
def target(m, order):
    """Value of the first candidate in `order` that is a key on the receiver's map."""
    return next(value(m, c) for c in order if value(m, c))


def two_pass(is_key, p_first, p_second):
    """Check whether the first candidate is a key on the receiver's map; look it up if so, else look up the second."""
    return pick(p_first) if is_key else pick(p_second)


def stage_a(lab, kind, seed, n, soft=True):
    rng = random.Random(seed); maps = {c: [receiver_map(rng, c) for _ in range(n)] for c in CELLS}; res = {}
    for cell, mm in maps.items():
        r = {}; look = {}
        for first in 'xy':                                   # which candidate is the heavier / first-listed one
            order = [(m['x'], m['y']) if first == 'x' else (m['y'], m['x']) for m in mm]
            gold = [target(m, o) for m, o in zip(mm, order)]
            for lane in ['hard', 'list']:
                pp = lab.ask(kind, [(m['edges'], lane, o[0] if lane == 'hard' else list(o)) for m, o in zip(mm, order)])
                r[f'{lane}_{first}_first'] = dict(correct=sum(pick(p) == g for p, g in zip(pp, gold)), n=n, probs=pp)
                if lane == 'hard': look[first] = pp
        said = {c: lab.member([(m['edges'], m[c]) for m in mm]) for c in 'xy'}
        truth = {c: [value(m, m[c]) is not None for m in mm] for c in 'xy'}
        r['membership'] = dict(n=2 * n, correct=sum(a == b for c in 'xy' for a, b in zip(said[c], truth[c])))
        r['lookup_top_probability'] = {name: float(np.median(v)) if v else None for name, v in
                                       [('median_when_key_present', [max(p) for c in 'xy' for p, t in zip(look[c], truth[c]) if t]),
                                        ('median_when_key_missing', [max(p) for c in 'xy' for p, t in zip(look[c], truth[c]) if not t])]}
        for first, second in ['xy', 'yx']:
            gold = [target(m, (m[first], m[second])) for m in mm]
            r[f'list2pass_{first}_first'] = dict(n=n, correct=sum(two_pass(k, a, b) == g for k, a, b, g in zip(said[first], look[first], look[second], gold)))
        if soft:
            pp = lab.ask(kind, [(m['edges'], 'soft', [1 / 8] * 8) for m in mm])
            r['floor'] = dict(answers_x=sum(pick(p) == value(m, m['x']) for p, m in zip(pp, mm)),
                              answers_y=sum(pick(p) == value(m, m['y']) for p, m in zip(pp, mm)), n=n, probs=pp)
            for lane in ['soft', 'soft_normed', 'soft_rolled']: r[lane] = {}
            for w in WEIGHTS:
                for lane in ['soft', 'soft_normed', 'soft_rolled']:
                    packets = [onehot2(m['x'], m['y'], w) for m in mm]
                    if lane == 'soft_rolled': packets = [p[-1:] + p[:-1] for p in packets]
                    pp = lab.ask(kind, [(m['edges'], 'soft_normed' if lane == 'soft_normed' else 'soft', p) for m, p in zip(mm, packets)])
                    gold = [target(m, (m['x'], m['y']) if w >= 0.5 else (m['y'], m['x'])) for m in mm]
                    r[lane][str(w)] = dict(correct=sum(pick(p) == g for p, g in zip(pp, gold)),
                                           answers_x=sum(pick(p) == value(m, m['x']) for p, m in zip(pp, mm)),
                                           answers_y=sum(pick(p) == value(m, m['y']) for p, m in zip(pp, mm)), n=n, probs=pp)
        res[cell] = r
    return maps, res


def gate_a(res):
    g = {'hard_both_x': res['both']['hard_x_first'], 'hard_both_y': res['both']['hard_y_first'],
         'hard_x_only': res['x_only']['hard_x_first'], 'hard_y_only': res['y_only']['hard_y_first']}
    for c in CELLS:
        for f in 'xy': g[f'list2pass_{c}_{f}_first'] = res[c][f'list2pass_{f}_first']
    return {k: v['correct'] / v['n'] for k, v in g.items()}


def stage_b(lab, kind, seed, n, soft=True):
    rng = random.Random(seed); out = {}
    smaps = [sender_map(rng) for _ in range(n)]
    valid = [rng.randrange(2) for _ in range(n)]              # which candidate the receiver can use; sender never sees this
    rmaps = [receiver_map(rng, 'x_only' if v == 0 else 'y_only', *m['candidates']) for m, v in zip(smaps, valid)]
    gold = [value(r, m['candidates'][v]) for r, m, v in zip(rmaps, smaps, valid)]
    for who in ['qwen', 'smol']:
        packets = lab.send(who, smaps); ranked = [sorted(LABELS, key=lambda c: -p[LABELS.index(c)]) for p in packets]
        top_valid = [rk[0] == m['candidates'][v] for rk, m, v in zip(ranked, smaps, valid)]
        pair_mass = [sum(p[LABELS.index(c)] for c in m['candidates']) for p, m in zip(packets, smaps)]
        runner = [min(p[LABELS.index(c)] for c in m['candidates']) for p, m in zip(packets, smaps)]
        lanes = dict(hard=[(r['edges'], 'hard', rk[0]) for r, rk in zip(rmaps, ranked)],
                     second=[(r['edges'], 'hard', rk[1]) for r, rk in zip(rmaps, ranked)],
                     list=[(r['edges'], 'list', rk[:2]) for r, rk in zip(rmaps, ranked)],
                     oracle=[(r['edges'], 'hard', m['candidates'][v]) for r, m, v in zip(rmaps, smaps, valid)])
        if soft:
            lanes.update(soft=[(r['edges'], 'soft', p) for r, p in zip(rmaps, packets)],
                         soft_top2_equal=[(r['edges'], 'soft', onehot2(rk[0], rk[1], 0.5)) for r, rk in zip(rmaps, ranked)],
                         soft_rolled=[(r['edges'], 'soft', p[-1:] + p[:-1]) for r, p in zip(rmaps, packets)],
                         floor=[(r['edges'], 'soft', [1 / 8] * 8) for r in rmaps])
        scored = {}; answers = {lane: lab.ask(kind, trials) for lane, trials in lanes.items()}
        picks = {lane: [pick(p) for p in pp] for lane, pp in answers.items()}
        said = lab.member([(r['edges'], rk[0]) for r, rk in zip(rmaps, ranked)])
        picks['list2pass'] = [two_pass(k, a, b) for k, a, b in zip(said, answers['hard'], answers['second'])]
        answers['list2pass'] = [None] * n; del picks['second']
        for lane, got in picks.items():
            pp = answers[lane]; ok = [a == g for a, g in zip(got, gold)]
            scored[lane] = dict(correct=sum(ok), n=n,
                                when_sender_top1_valid=[sum(o for o, t in zip(ok, top_valid) if t), sum(top_valid)],
                                when_sender_top1_not_valid=[sum(o for o, t in zip(ok, top_valid) if not t), n - sum(top_valid)],
                                hits=ok, probs=pp)
        out[who] = dict(packets=packets, mean_entropy_bits=float(np.mean([entropy_bits(p) for p in packets])),
                        mean_mass_on_true_pair=float(np.mean(pair_mass)), mean_runner_up_weight=float(np.mean(runner)),
                        median_runner_up_weight=float(np.median(runner)),
                        top2_is_true_pair=sum(set(rk[:2]) == set(m['candidates']) for rk, m in zip(ranked, smaps)),
                        top1_is_first_listed=sum(rk[0] == m['first_listed'] for rk, m in zip(ranked, smaps)),
                        top1_valid_for_receiver=sum(top_valid), runner_up_weights=runner, lanes=scored)
    return dict(sender_maps=smaps, receiver_maps=rmaps, valid_index=valid, gold=gold, senders=out)


def main():
    t0 = time.perf_counter(); lab = Lab()
    dev = {}
    for kind in TEMPLATES:
        _, r = stage_a(lab, kind, SEEDS['dev_a'], N['dev'], soft=False); g = gate_a(r)
        dev[kind] = dict(text_lanes=g, total=sum(g.values()), minimum=min(g.values()))
    kind = max(dev, key=lambda k: (dev[k]['minimum'], dev[k]['total']))
    out = dict(design=DESIGN, device=str(lab.dev), dtype=str(lab.dt), seeds=SEEDS, n=N,
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               dev_text_lanes=dev, template=kind)
    # gate on the test maps with text lanes only, before any soft lane is scored
    _, text_only = stage_a(lab, kind, SEEDS['test_a'], N['test_a'], soft=False); gate = gate_a(text_only)
    out['gate'] = dict(threshold=GATE, lanes=gate, passed=min(gate.values()) >= GATE)
    target_file = HERE / 'results.json'
    if not out['gate']['passed']:
        out.update(status='not run', reason='Text gate failed on the test maps; soft lanes not scored.')
        target_file.write_text(json.dumps(out, indent=2)); print(json.dumps({k: v for k, v in out.items() if k != 'design'}, indent=1)); return
    maps, a = stage_a(lab, kind, SEEDS['test_a'], N['test_a'])
    b = stage_b(lab, kind, SEEDS['test_b'], N['test_b'])
    out.update(status='complete', stage_a=dict(maps=maps, results=a), stage_b=b, elapsed_s=time.perf_counter() - t0)
    tmp = target_file.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=2)); tmp.replace(target_file)
    brief = {c: {k: (v['correct'] if 'correct' in v else {w: x['correct'] for w, x in v.items()}) for k, v in a[c].items() if k != 'floor'} for c in CELLS}
    print(json.dumps(dict(template=kind, gate=out['gate'], stage_a=brief,
                          stage_b={w: {l: (s['correct'], s['when_sender_top1_not_valid']) for l, s in v['lanes'].items()} for w, v in b['senders'].items()}), indent=1))


if __name__ == '__main__':
    main()
