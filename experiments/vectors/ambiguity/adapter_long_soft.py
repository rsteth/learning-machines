"""Control for adapter_long.py: the plain soft lane given the same longer training.

adapter_long.py extended only the re-rendering lane, so its 85 of 96 was compared with a plain
blend trained for a quarter as long. This script gives the plain soft lane the same 1,600 steps,
seeds, data and selection rule, so the two can be compared at equal training. Decided after the
re-rendering result was seen; step count and rule copied from that run and fixed before this one
started. Run once.
"""
import copy, hashlib, json, random, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter as A  # noqa: E402

LANE, STEPS, EVAL_EVERY = 'soft', 1600, 160
DESIGN = {
    "why": "adapter_long.py compared a re-rendered packet trained for 1,600 steps with a plain blend trained for 400. This is the plain blend at 1,600.",
    "change": f"{STEPS} steps instead of {A.STEPS}, checkpoint every {EVAL_EVERY} chosen on the same dev maps. Same seeds, batch, step size and data generator as adapter_long.py.",
    "fixed_in_advance": "the step count and the selection rule, copied from adapter_long.py before any step was run. One run.",
    "what_counts": "Stage B with Qwen sending. If the plain blend also climbs to the mid-80s, the extra training was what mattered and the re-rendering network was not needed. If it stays near 52, the learned rendering was.",
}


def main():
    t0 = time.perf_counter()
    raw = (HERE / 'results.json').read_bytes(); prior = json.loads(raw); assert prior['status'] == 'complete'
    rx = A.Receiver32(prior['template']); b = prior['stage_b']
    a_trials = A.stage_a_trials(prior['stage_a']['maps'])
    taken = {A.signature(dict(m, edges=[tuple(e) for e in m['edges']])) for mm in prior['stage_a']['maps'].values() for m in mm}
    taken |= {A.signature(dict(m, edges=[tuple(e) for e in m['edges']])) for m in b['receiver_maps']}
    rng = random.Random(A.SEEDS['dev']); dev = []
    for cell in A.CELLS:                                  # identical to adapter.py's dev maps
        for _ in range(12):
            while True:
                m = A.fork.receiver_map(rng, cell)
                if A.signature(m) not in taken: break
            taken.add(A.signature(m))
            for heavy in (0.55, 0.75, 0.93):
                for w in (heavy, 1 - heavy):
                    order = (m['x'], m['y']) if w >= 0.5 else (m['y'], m['x'])
                    dev.append(A.trial(m, A.onehot2(m['x'], m['y'], w), A.target(m, order)))

    torch.manual_seed(A.SEEDS['torch']); rng = random.Random(A.SEEDS['train'])
    ad = A.Adapter(rx, LANE); params = [p for p in ad.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=A.LR); curve = []; best = (-1, None, 0)
    for step in range(1, STEPS + 1):
        batch = [A.sample(rng, taken) for _ in range(A.BATCH)]
        logits = ad(rx, batch); gold = torch.tensor([A.LABELS.index(t['gold']) for t in batch], device=rx.dev)
        loss = torch.nn.functional.cross_entropy(logits, gold)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, A.CLIP); opt.step()
        if step % EVAL_EVERY == 0 or step == A.STEPS:
            acc = sum(g == t['gold'] for g, t in zip(A.picks(rx, ad, dev), dev)) / len(dev)
            curve.append(dict(step=step, loss=float(loss.detach()), dev_accuracy=acc))
            if step % EVAL_EVERY == 0 and acc > best[0]: best = (acc, copy.deepcopy(ad.state_dict()), step)
            print('step', step, 'loss', round(float(loss.detach()), 3), 'dev', round(acc, 3), round(time.perf_counter() - t0), 's', flush=True)
    ad.load_state_dict(best[1])
    res = dict(curve=curve, chosen_step=best[2], dev_accuracy=best[0], trainable_parameters=sum(p.numel() for p in params),
               stage_a=A.score_a(rx, ad, a_trials), stage_b={who: A.score_b(rx, ad, b, who) for who in ['qwen', 'smol']})
    print('chosen step', best[2], 'dev', round(best[0], 3), 'stage B', {w: (v['correct'], v['when_sender_top1_not_valid']) for w, v in res['stage_b'].items()}, flush=True)
    out = dict(design=DESIGN, lane=LANE, steps=STEPS, seeds=A.SEEDS, device=str(rx.dev), dtype='torch.float32',
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               adapter_sha256=hashlib.sha256((HERE / 'adapter.py').read_bytes()).hexdigest(),
               prior_sha256=hashlib.sha256(raw).hexdigest(), trained={LANE: res}, elapsed_s=time.perf_counter() - t0)
    (HERE / 'adapter-long-soft.json').write_text(json.dumps(out, indent=2))
    print('wrote adapter-long-soft.json', round(out['elapsed_s']), 's')


if __name__ == '__main__':
    main()
