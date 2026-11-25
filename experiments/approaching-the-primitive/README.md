# Approaching the primitive — pilot 0.1

A small, reproducible Learning Machines experiment: do prediction loss, latent geometric fidelity and the ability to compose operations improve together?

## Run

Python 3.10+; CPU only. In a virtual environment:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --seeds 5 --epochs 1000 --out results.csv
```

`results.csv` contains the recorded five-seed pilot; `run.log` is its final-checkpoint output. No internet, GPU, model API, or external dataset is used. Seed controls both the label permutation/split and model initialization. Checkpoints: 0, 10, 30, 100, 300, final.

## World and models

32 states have randomly permuted integer IDs. The evaluator knows their true cyclic positions; models receive only ID, signed movement, and destination labels. Familiar actions are ±1, ±2, ±3, ±5, ±7; 7 of 10 per start are used for training, the remaining 3 for held-out evaluation. The long-action test is ±8 through ±12, entirely absent from training. Training uses the exact soft target distribution: with probability .95 the deterministic destination is observed, otherwise a uniform draw over all 32 labels. This is an analytically specified noisy observation channel, not sampled noise. Top-1 accuracy measures the deterministic endpoint, not a noisy draw. The Bayes cross-entropy floor is about 0.519691 bits per outcome. Uniform guessing yields 5 bits.

- Lookup: stores each training pair; uniform distribution on unknown pairs. Top-1 ties are resolved by argmax (lowest label), so observed accuracy need not be exactly chance.
- Free: trainable two-dimensional state embeddings plus a two-hidden-layer tanh MLP taking the signed action as a scalar; an untied categorical head.
- Rotation: trainable state phases and a single trainable angle per unit action; a tied cosine-softmax decoder with learnable scale. It is explicitly given circular topology and rotation composition, not the original arrangement or unit angle. It is not an architecture-neutral demonstration of spontaneous discovery. The decoder is misspecified for the uniform contamination channel, which helps explain why loss remains above the Bayes floor even when top-1 accuracy is perfect. Models differ in parameter count and inductive bias. Do not interpret the comparison as a controlled causal estimate of the effect of geometric fidelity.

## Metrics

- Train/heldout/long bits: expected cross-entropy under the known target distribution, in base 2. Perplexity = 2**bits. This is not Shannon entropy of the model's output distribution.
- Train/heldout/long acc: deterministic endpoint accuracy.
- Compose acc: greedy two-step prediction on all starts and all pairs of familiar actions; includes both trained and untrained individual pairs, so not an independent held-out-only score.
- Shape error: Frobenius residual after centering, unit Frobenius scaling and orthogonal Procrustes alignment, including reflection (zero is exact similarity). Applies to neural state embeddings; no geometry is assigned to lookup.
- Distance rho: Spearman correlation of pairwise Euclidean chord distances versus true circle chord distances. For the true circle these ranks also order shortest-arc distances. Ties in reference distances are rounded to numerical precision.
- Winding: best-matching cyclic Fourier harmonic of learned phases, modulo N; winding coherence is the absolute mean complex phase agreement. The true geometry is used only at evaluation. Winding 1 or N-1 preserves the original circular adjacency. Other coprime windings are invertible re-encodings; noncoprime windings collapse states.

## Pilot results (mean across five seeds)

| Model | Train bits | Held-out bits | Long bits | Held-out acc | Long acc | Compose acc | Distance rho |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lookup | .520 | 5.000 | 5.000 | 3.96% | 3.13% | N/A | N/A |
| Free | .562 | 8.190 | 8.192 | 3.13% | 4.25% | 51.84% | .125 |
| Rotation | 2.751 | 2.765 | 2.756 | 76.67% | 79.63% | 80.07% | -.038 |

The rotation model converged to windings 23, 10, 3, 21, 26 (all phase coherences > .999). The three odd windings are invertible modulo 32 and achieved perfect held-out, long and composition accuracy; the two even windings collapse pairs of states, with imperfect endpoint accuracy. Thus successful operation need not imply high fidelity under a similarity-only geometric metric. This is a small exploratory run, not statistical evidence of a universal model phenomenon.

## Exact counterexample

For true positions x in Z_N, encode z_k(x)=exp(2*pi*i*k*x/N). Then z_k(x+a)=z_k(x)*z_k(a). When gcd(k,N)=1, the encoding is injective and a decoder can recover every destination despite distorted shortest-arc distances. When gcd(k,N)>1, some states coincide. `test_experiment.py` checks both cases and confirms the split does not leak long actions.

## Next release gate (proposed, not implemented)

1. Separate world seed from model seed; train independent architectures and initializations on the *same* world and compare representation alignment on held-out states. Use pre-registered seeds and confidence intervals, matched budgets, several embedding dimensions, calibrated decoders, and more data fractions. Include a random-transition null world, label-permutation control, and true metric/distance supervision in a separate treatment. Compare an oracle predictor and a random invertible re-encoding with identical prediction distributions.
2. Add unconstrained shared transition operators (e.g., a learned linear map, recurrent operator, and small transformer on trajectory tokens). A circle-constrained architecture tests a prior, not emergence. Evaluate held-out action compositions, inverse/identity relations, long rollouts, and cross-model transfer after a similarity transformation learned on disjoint anchors; compare to flexible alignments as controls. For cyclic groups, report equivalence under admissible group automorphisms separately from original metric fidelity.
3. Generalize to a torus (two independent commuting actions), then a sphere with rotations about distinct axes (noncommuting). Generate known noisy categorical or discretized observations with specified Bayes floor. For a sphere, do not assume global 2D coordinates; use an appropriate embedding or intrinsic metric. Include observation channels that do and do not identify the canonical metric.
4. Plot training and held-out excess loss, geometric distortion, composition success, cross-seed alignment, and confidence intervals. Test associations across seeds and within training trajectories, avoiding treating adjacent checkpoints as independent. Select change points and metrics in advance. Report null and negative findings. Use disjoint validation and final test splits for model selection in the confirmatory study.
5. Export versioned compact JSON with metadata and checkpoint embeddings for an interactive article; keep full CSV and exact configs in the repo. The interactive should toggle true versus learned geometry, show actual loss/geometry curves, and allow a winding multiplier to demonstrate the counterexample. Label measured data versus illustrative figures. This pilot does not yet export embeddings or implement the web UI.

## Interpretation

A model's expected predictive cross-entropy is H(P)+KL(P||Q), averaged over contexts. Lower excess loss establishes better agreement with the target conditional distribution, not necessarily geometric proximity to a unique representation. If the observation process makes a specific metric identifiable, and the architecture and evaluator can recover it, then a joint decline in excess loss and metric distortion would support a narrower hypothesis. Distinguish fidelity to the observations, fidelity to the operations, and fidelity to the metric. A circle in this pilot is a finite cyclic state space embedded in a circle, not evidence of a continuous manifold recovered from finite data.
