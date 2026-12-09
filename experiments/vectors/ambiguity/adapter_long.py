"""Follow-up to adapter.py: the re-rendering lane was still improving when its 400 steps ran out.

adapter.py chose that lane's last checkpoint (dev 0.83, rising), so its result was cut off rather
than negative. This script trains the same lane, from the same seeds, for four times as long.
The step count was fixed before the run started and the checkpoint is again chosen on dev maps.
Nothing else changes; adapter.py is imported, not edited, so its recorded hash still holds.
Both runs are reported. The plain soft lane is not extended: its dev accuracy was flat from
step 80 to step 400.
"""
import copy, hashlib, json, random, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter as A  # noqa: E402

LANE, STEPS, EVAL_EVERY = 'soft_rerendered', 1600, 160
DESIGN = {
    "why": "adapter.py's soft_rerendered lane chose its last checkpoint with dev accuracy still rising (0.68, 0.72, 0.64, 0.73, 0.83).",
    "change": f"{STEPS} steps instead of {A.STEPS}, checkpoint every {EVAL_EVERY} chosen on the same dev maps. Same seeds, batch, step size and data generator, so the first {A.STEPS} steps repeat the earlier run.",
    "fixed_in_advance": "the step count and the selection rule, before any step was run. One extension only.",
    "what_counts": "Stage B with Qwen sending, against the two-pass list (90) and the trained list (93). If it stays near the single symbol (49), four times the training did not teach this receiver to read a blend either.",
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
    (HERE / 'adapter-long.json').write_text(json.dumps(out, indent=2))
    print('wrote adapter-long.json', round(out['elapsed_s']), 's')


if __name__ == '__main__':
    main()
