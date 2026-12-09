# Looser translations

The bridge that worked in the [interference experiment](../interference/README.md) (117 of 280 from vectors alone) was a plain least-squares map fitted on 96 MBPP programs, the same family of code it was then tested on. People who report this kind of thing working tend to be looser about it: they fit on whatever text is lying around, train the translator on the receiver's own loss instead of matching vectors, share only some layers, or feed the receiver's input side instead of its cache. This run tries each of those on the same 280 tasks.

Same task, same sets and same scoring rule as before. The design and predictions in [bridges.py](bridges.py) were written before the 280 were scored, and every choice (penalty, sender layer, training checkpoint) was made on material that is not MBPP. Results are in [bridges.json](bridges.json).

## The calibration material

[corpus.py](corpus.py) collects every documented function in this Python's standard library (3.11.17), strips identifiers and docstrings the same way the experiments strip MBPP, and keeps the first line of each docstring as a plain description. That gives 4,616 functions after dropping one whose stripped code matched an MBPP program. The first 2,000 (fixed shuffle) are for fitting and training. The next 80 form ten sets of eight used for every choice: each function's description is scored against the eight messages in its set, so "dev accuracy" below is out of 80.

The corpus file is rebuilt by the script and not committed. Its hash is recorded in the results.

## What was tried

All lanes send 8 slots from SmolLM2 to Qwen, as before.

- **Reference.** The 96-program MBPP bridge. It had to reproduce 117 exactly before anything else was trusted, and did.
- **Fitted elsewhere.** The same ridge fitted on 96 standard-library functions, and on 2,000.
- **Some layers only.** The 2,000-function bridge used in layers 0 to 8, 9 to 18 or 19 to 27, with Qwen's content-free average cache in the rest.
- **Trained on the receiver's loss.** The 2,000-function bridge as a starting point, then 300 steps of gradient descent through frozen Qwen so that each function's description becomes more likely after the same cue the retrieval task uses. The trained object is the same per-layer linear map, so the sender does no extra work.
- **Soft tokens.** Eight vectors placed at Qwen's input instead of in its cache, so Qwen builds its own cache from them. One version fitted by ridge to Qwen's pooled input embeddings, one trained through Qwen as above, and a control that uses Qwen's own pooled input embeddings with no translation at all.
- **Content-free controls.** Eight free soft tokens trained on the same loss with no program behind them, and the average cache. These measure how much a message can lower the score without saying anything.

Each lane was also scored with every candidate given another candidate's message.

## Results

Right first choice out of 280 (35 expected from guessing).

| Message | Right | Shuffled | Right program's score against no message (nats) |
|---|---:|---:|---:|
| MBPP bridge, 96 programs (reference) | 117 | 23 | +0.11 |
| Standard-library bridge, 96 functions | 79 | 30 | +0.21 |
| Standard-library bridge, 2,000 functions | 104 | 28 | +0.17 |
| ... layers 0 to 8 only | 45 | 30 | +0.34 |
| ... layers 9 to 18 only | 92 | 26 | −0.02 |
| ... layers 19 to 27 only | 145 | 17 | −0.04 |
| ... trained through the receiver | 146 | 22 | −0.20 |
| Soft tokens, ridge | 48 | 30 | −0.02 |
| Soft tokens, trained | 49 | 30 | −0.20 |
| Soft tokens, Qwen's own embeddings (control) | 59 | 38 | −0.02 |
| Trained constant (no content) | none | none | −0.41 |
| Average cache (no content) | none | none | −0.01 |

For scale, from the [timing run](../frontier/README.md) on the same tasks: SmolLM2's 20-token summary got 121, its 40-token summary 168, and Qwen's own cache squeezed to 8 slots 152.

## The predictions, scored

1. *The 96-function library bridge is above chance but below the MBPP bridge.* Held: 79 (p = 2e-12 against chance), behind the MBPP bridge by 63 tasks to 25 (p = 6e-5).
2. *The 2,000-function library bridge is at least level with the MBPP bridge.* Missed, narrowly: 104 against 117. The two cannot be told apart on 280 tasks (36 to 23, p = 0.12), but the library bridge did not catch up.
3. *Middle layers carry more than the bottom or top band.* Wrong. The top band carried the most by a wide margin (145, against 92 for the middle and 45 for the bottom).
4. *Soft tokens by ridge are weak, and training through the receiver improves both kinds of bridge.* Half right. The ridge soft tokens were weak (48). Training lifted the cache bridge from 104 to 146 (80 tasks gained, 38 lost, p = 0.0001) and did nothing for soft tokens (48 to 49).

## What it shows

**The bridge travels.** A linear map that has never seen an MBPP program, fitted on standard-library code, puts the right program first 104 times out of 280, three times the guessing rate, and falls to 28 when messages are swapped. More calibration text helps (79 with 96 functions, 104 with 2,000, p = 0.0008). So the earlier result was not a trick of fitting on the benchmark's own family. It does cost something to fit elsewhere: each bridge does better on its home ground. On the library dev sets the MBPP bridge scored 16 of 80 and the library bridge 40 of 80.

**Training on the receiver's loss beats matching vectors.** The trained bridge got 146, well above the map it started from and above the MBPP reference (74 to 45, p = 0.01, unplanned comparison). It had two things the ridge did not: 2,000 pairs of code and description, and a loss shaped like the test. It still never saw an MBPP task. Its dev accuracy on library functions was 72 of 80, which says how much better it is on the kind of text it was trained on.

**That puts vectors level with the receiver's own squeezed cache.** These comparisons were made afterwards from saved scores ([posthoc.py](posthoc.py)), so read them as description. The trained bridge (146) is ahead of SmolLM2's 20-token summary (121, p = 0.03), behind its 40-token summary (168, p = 0.05), and indistinguishable from Qwen's own cache squeezed to the same 8 slots (152, p = 0.63). A different, smaller model, translated, now does about as well as the receiver's own states do through the same squeeze. The translation is no longer the weak link here; the squeeze is. Because the trained map has the same shape as the ridge, its cost to the sender is the same by construction (about 50 ms in the timing run). It was not re-timed.

**An unplanned finding: translating only the top third of the layers did just as well, with no training.** Using the plain ridge bridge in layers 19 to 27 and leaving Qwen's average cache below gave 145, far above the same bridge used in every layer (104; 72 tasks gained, 31 lost, p = 7e-5). The bottom band on its own is close to useless and actively hurts: it gets 45 and makes the right program's description 0.34 nats *less* likely than no message. A reasonable reading is that translated low-layer entries are mostly noise that the receiver's later layers then have to work around. But this contradicts what I predicted, the library dev sets gave no hint of it (38 of 80 for the top band against 40 of 80 for all layers), and it was found on the 280. It needs tasks outside that set before it counts as confirmed. Training and the top-band trick reach the same score by different routes (63 tasks won by one, 62 by the other), and nobody has tried both together.

**Soft tokens did not work here, and the control says why.** Qwen's *own* input embeddings, mean-pooled to eight vectors with no translation, got only 59, with the swapped control at 38. Eight averaged embeddings are a poor container whoever fills them. That is a statement about this container, not about feeding the input side in general: the published soft-token methods place one vector per position and do not average. The trained version was also still improving on dev when its 300 steps ran out (34 of 80 at the last checkpoint, 15 before training) while scoring 49 on MBPP, so it is under-trained as well as badly packed.

**Lower scores are not evidence of content.** Eight trained vectors with no program behind them make every description 0.41 nats more likely, more than the trained bridge's 0.20 for the right program. A message can make the receiver more fluent without telling it anything. The claims above rest on which candidate comes first and on the swapped controls, not on the score going down.

## Limits

- Standard-library code and MBPP are both Python. This is travel across kinds of Python, not across kinds of text, tasks or languages.
- One sender, one receiver, one seed. The trained lanes ran 300 steps because a step through the receiver takes one to two seconds on this Mac; they are a first look, not a tuned result.
- The dev sets are small (80 questions), so the checkpoint and layer choices made on them are noisy.
- The top-band result and every comparison against the timing run's lanes are unplanned.
- The 280 tasks have now been scored in four experiments. Nothing was tuned on them, but each new lane is another look at the same tasks.

## Replay

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python looser/corpus.py
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python looser/bridges.py
    .venv/bin/python looser/posthoc.py

The first is quick and must be run with the same Python version to rebuild the same corpus. The second takes about 40 minutes with nothing else on the GPU (`--smoke` for a quick check). The third reads saved scores and takes a second.
