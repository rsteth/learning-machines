# Rosetta: pass a checkpoint, not an answer

The earlier cross-model experiment tried to match all layers' raw KV caches. Here we ask a narrower, easier-to-audit question: can a donor send an intermediate node in an agreed coordinate system, and can the receiver use that node to continue in its own map?

## Evidence and boundaries

V1 uses 96 synthetic calibration permutations and fits a ridge map from frozen donor hidden state to eight named coordinates (192 labeled checkpoint activations in total). The donor was **given** the intermediate node, not asked to infer it. We use the eight soft weights to mix receiver token embeddings and inject them at one reserved position. Qwen reads the recipient graph; no exact endpoint or original donor graph is given to its prompt. No model weights were updated.

A separate 24-map development set chooses the prompt. It is not scored as held-out. The 64 V1 test permutations are held out of training and development. The receiver's text control uses the same position, with the corresponding real token embedding. One-hot tensor injection was verified to match the real text control numerically. The role letters are independently permuted for each map; the structural motif is fixed. This is not evidence of broad graph generalization.

| V1 on 64 maps | Original route | Donor state in recipient map | Change only recipient outgoing edge | Sham swap |
|---|---:|---:|---:|---:|
| Text | 37 | 43 | 42 | not applicable |
| Qwen → lexicon → Qwen | 37 | 43 | 42 | 37 |
| SmolLM2 → lexicon → Qwen | 37 | 43 | 42 | 37 |
| Wrong coordinate order | — | 6 | — | — |
| Norm-scaled untranslated Qwen state | — | 6 | — | — |

**Interpretation.** The agreed coordinates can carry a supplied checkpoint across model families. The mixed result cannot be obtained by copying the original target endpoint or the donor endpoint. When the outgoing recipient edge is edited, the mixed endpoint is different again. The soft lexicon did not improve on text in V1. Its encoded state fits in eight FP16 values (16 raw bytes before framing), but a perfect discrete node ID needs only three bits here. Model confidence is not calibrated. The initial one-hop text gate, at least 48/64 in each of three text lanes, failed; a long rollout on that benchmark would be hard to interpret. Do not call this autonomous chain-of-thought.

Open viewer.html for a map-by-map readout. The top row tells the original, donor, and mixed route; the chart comes from the actual receiving model's probabilities among the eight answer tokens.

## Rosetta options

1. **Named protocol / shared lexicon.** Typed fields or short symbols and explicit versioning. Best control and easiest to audit, cheap to transmit; cannot preserve features outside the schema. An ideal first baseline for continuity attributes such as identity, screen direction and camera framing.
2. **Soft lexicon.** Send weights over named anchors, then render them into each receiver's local embedding coordinates. Inspect the closest anchors and keep residual uncertainty. V1 demonstrates transport of a known state, not that mixing alternatives improves reasoning. To test an advantage, introduce graded ambiguity and compare with crisp symbols at the same evidence or wire budget.
3. **Shared latent hub.** Calibrate each model against matched anchor examples and give it an encoder/decoder. Relative similarities can reduce dependence on arbitrary coordinate rotations. This can scale better than fitting every pair, but common examples do not guarantee universal geometry or identical meaning. Test held-out models and prompt families with causal state swaps, not embedding similarity alone. See [Relative representations](https://arxiv.org/abs/2209.15430).
4. **Direct translator / learned codebook.** Fit a pair-specific bridge to the receiver's continuation objective, or quantize into small learned IDs. A specialist can preserve features that a manually named protocol drops, but it is less transparent and needs alignment data. An autoregressive third model is a poor first move if speed was the original goal. See [Cache-to-Cache](https://arxiv.org/abs/2510.03215).
   
My next choice: named protocol as the control, soft lexicon as the experiment. Only expand the message space when there is a demonstrated failure of the smaller protocol. A human-readable label is a probe, not an exhaustive translation of a hidden state.

## Replay

From the parent experiment environment reuse the same pinned model folders. Run offline:
   
    python rosetta/run.py
    python rosetta/view.py
    python rosetta/rollout.py
    open rosetta/viewer.html

V2 uses fresh evaluation permutations, dictionary-style prompts, and the same gate. Run python rosetta/v2.py then python rosetta/rollout.py --v2. The rollout script writes an explicit no-run record if the matched-control gate fails. All generated graphs, score arrays, seeds, and digests are saved. No weights are downloaded or updated by these scripts.

## V2: fresh one-hop result

V2 uses a dictionary-shaped prompt, chosen on a separate development split (47/48 combined candidate swaps versus the other template's 43/48). Neither template is selected by inspecting V2 test results. No V1 test permutation was reused.

| V2 on 64 maps | Original route | Donor state in recipient map | Change only recipient outgoing edge | Sham swap |
|---|---:|---:|---:|---:|
| Text | 63 | 64 | 64 | — |
| Qwen → lexicon → Qwen | 63 | 64 | 64 | 63 |
| SmolLM2 → lexicon → Qwen | 63 | 64 | 64 | 63 |
| Wrong coordinate order | — | 0 | — | — |
| Norm-scaled untranslated Qwen state | — | 1 | — | — |

The hard token embedding reproduced text readout. Both translated sender states produced the prescribed mixed answer even when the recipient's outgoing edge changed. This rules out merely returning the donor endpoint on these examples, but the donor was told its state and the receiver merely followed one edge. Prompt format made an enormous difference, and compression into named coordinates so far only matches our text baseline. Use v2/viewer.html for the updated visual replay; it was checked in headless Chrome at phone width.

## V2: three-hop follow-up, after passing the one-hop gate

With the gate met, fitted a ridge output head on frozen Qwen activations from 768 supervised one-edge cases in branching maps. Evaluation used 48 new shuffled 8-node directed cycles, a different graph structure from those used to fit the head. At each move, Qwen reads the map again. Its output is either rounded to one symbol (hard) or fed back as the full vector of eight symbol weights (soft). Soft feedback did not select or decode any intermediate token.

| Lane | Hop 1 / 48 | Hop 2 / 48 | Hop 3 / 48 |
|---|---:|---:|---:|
| Qwen native, hard | 48 | 47 | 47 |
| Qwen native, soft | 48 | 47 | 47 |
| Fitted head, hard | 48 | 48 | 48 |
| Fitted head, soft | 48 | 47 | 47 |
| Noise state | 9 | 7 | 3 |

This is a useful positive result: a labeled continuous state can support three successive decisions without turning each state into a token. It did not improve accuracy over taking the most likely symbol. Since Qwen already solved the lookup with this prompt, the head is not evidence that latent computation unlocked a new reasoning skill. We re-read the map each hop and did not measure efficiency. Next: intentionally withhold enough evidence that two intermediate states are viable, reveal a disambiguating fact later, and compare hard top-1, top-k plus weights, and richer vectors at matched compute and payload. The question is whether retaining uncertainty earns the complexity, not whether vectors can encode a letter.
