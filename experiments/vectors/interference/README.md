# Interference: what the translated cache did to the receiver

The first two-model run reported that the translated eight-slot cache picked the right program 8 times in 48, and called that too small to trust. A second look at its saved scores suggested something more specific: Qwen predicted the task description *worse* with the translated cache than with no message at all, by about the same amount for the right program and a wrong one. That was noticed after the fact on 48 cases, so this folder tests it on tasks the first run never touched, and then looks for the cause.

No benchmark code is executed. No model weights are updated. Everything is the same two frozen models, the same scoring rule (Qwen's mean negative log-likelihood of the task description) and the same eight-candidate sets design as `run.py`.

## What was fixed before the fresh tasks were scored

The design and predictions are in the `DESIGN` block at the top of [confirm.py](confirm.py) and copied into [confirm.json](confirm.json).

- **Gate.** The script re-derives every lane of the saved run on the original 48 cases, including the shuffled lanes, by replaying the original random draw. It refuses to continue unless its scores match the saved ones. They matched exactly (largest difference 0.0; 5e-7 for the own-cache diagnostic).
- **Pools.** 424 MBPP tasks are usable. The original 48 are kept as a diagnostic only. Of the other 376, 96 drawn at random are set aside for calibration and the remaining **280 are the test**.
- **Two bridges.** *Template* is the published recipe: 96 generated passages from two templates, ridge penalty 1. *Code* is a different method and is labelled as one: the same ridge fitted on the 96 set-aside MBPP programs, with the penalty chosen inside those 96 (72 to fit, 24 held out; 100 won).
- **Content-free lanes.** The template bridge's intercept alone in all eight slots, and the per-slot average of Qwen's own cache over the 96 set-aside programs. These separate "eight injected slots cost something" from "this candidate's cache costs something".
- **Predictions.** P1: the right program's translated cache raises the task's cost in more than 75% of fresh tasks. P2: its top-1 is indistinguishable from chance, while Qwen's own pooled cache is clearly above it. P3: summary plus vectors is below the summary alone and no better than the summary plus another candidate's vectors. No prediction was made about the intercept or the code bridge.

## Result on 280 fresh tasks

Chance is 35/280. "Cost" is the change in nats per task token against sending nothing (2.68 on average); negative means the message helped. Intervals are 95%, resampling tasks.

| What Qwen received | Top-1 | Cost of the right program's message | Cost of a wrong program's message |
|---|---:|---:|---:|
| Original code | 255 (91%) | −0.45 | +0.08 |
| English summary | 168 (60%) | −0.13 | +0.10 |
| Qwen's own cache, eight slots | 152 (54%) | +0.12 | +0.36 |
| **Code bridge** | **117 (42%)** | +0.11 | +0.24 |
| Code bridge, another candidate's cache | 23 (8%) | n/a | n/a |
| Template bridge (the published recipe) | 43 (15%) | **+1.67** | **+1.63** |
| Template bridge, another candidate's cache | 29 (10%) | n/a | n/a |
| Summary + template-bridge cache | 62 (22%) | +1.12 | +1.21 |
| Summary + another candidate's cache | 61 (22%) | n/a | n/a |
| Content-free: template intercept only | — | +0.26 | |
| Content-free: Qwen's average cache | — | +0.01 | |

The shuffled rows deal each candidate another candidate's cache, so no slot holds "the right program's message" and the cost columns do not apply; their per-position scores are in the JSON.

All three predictions held.

- **P1.** The right program's template-bridge cache made the task harder to predict than no message in 243 of 280 tasks (sign test p ≈ 3e-38), by 1.67 nats on average [1.38, 1.98].
- **P2.** Top-1 was 43/280, interval [11.4%, 19.6%], which includes chance (one-sided p = 0.09). The right program's cache cost the same as a wrong program's: the gap is −0.04 nats [−0.38, +0.26]. Qwen's own pooled cache scored 152/280.
- **P3.** Summary plus vectors, 62, against the summary alone, 168 (125 tasks lost, 19 gained, p ≈ 3e-20). Against the summary with another candidate's vectors, 62 against 61 (p = 1.0).

The original 48 cases are in the same file for comparison and show the same pattern at a smaller size.

## What the extra lanes say about the cause

**It is not the cost of eight extra slots.** Qwen's own average cache costs nothing (+0.01 [−0.01, +0.04]). The template bridge's intercept costs +0.26. A real candidate's template-bridge cache costs 1.41 nats more than that intercept [1.13, 1.72]. The damage comes from what the bridge adds for each candidate.

**The template bridge does not predict Qwen's cache for code.** Scored against Qwen's own pooled keys and values, averaged over the 28 layers, with R² measured against the bridge's own intercept:

| Bridge | On unseen template passages | On the 280 fresh programs | Norm against Qwen's own | Predicted cache nearest to its own program's |
|---|---:|---:|---:|---:|
| Template, penalty 1 | +0.89 | **−1.59** | 1.18× | 58% |
| Code, penalty 100 | — (held-out code +0.73) | +0.72 | 0.98× | 97% |

The published bridge fits the kind of text it was fitted on and extrapolates so badly to real programs that predicting the same cache for everything would be closer. Its output still points in a program-specific direction more often than not (58% nearest-match against a 0.4% chance), so the trouble is error size, not an absence of content.

**Refitting on programs brings the channel to life.** With nothing changed except the calibration text and the penalty, the vector-only channel goes from 43/280 to 117/280 (p ≈ 2e-34 against chance; 117 against 23 for its shuffled control), with no English generated. The right program's cache now costs about what Qwen's own pooled cache does (+0.11 against +0.12). It remains below Qwen's own pooled cache (117 against 152, p ≈ 8e-6) and below the English summary (168).

## Follow-up, chosen after seeing the results

[followup.py](followup.py) and [followup.json](followup.json). These lanes were not pre-stated; treat them as exploratory. The script recomputes the code-bridge lane and matches `confirm.json` exactly.

The comparison above changed the calibration text and the penalty together, so this fills in the other two cells on the same 280 sets, and then looks at the hybrid:

| Calibration text | Penalty | R² on fresh programs | Top-1 | Cost of the right program's cache |
|---|---:|---:|---:|---:|
| Templates | 1 | −1.59 | 43 | +1.67 |
| Templates | 100 | +0.21 | 45 | +0.34 |
| Programs | 1 | +0.37 | 106 | +0.54 |
| Programs | 100 | +0.72 | 117 | +0.11 |

The penalty controls how much damage the cache does. The calibration text controls whether it carries the program. A stronger penalty on the template bridge removes most of the interference and still leaves no usable signal (45/280, against 35 expected from guessing; one-sided p = 0.047). Program calibration gives 106 or 117 at either penalty (the two are not distinguishable, p = 0.21).

**The hybrid fails because of where the cache sits, not because of the bridge.** Top-1 out of 280 when the summary follows eight cache slots:

| In front of the summary | Top-1 |
|---|---:|
| Nothing (the summary alone) | 168 |
| Qwen's own pooled cache for the right program | 108 |
| The right program's code-bridge cache | 92 |
| Another candidate's code-bridge cache | 83 |
| Qwen's content-free average cache | 70 |

Summary plus the right code-bridge cache was far below the summary alone (98 lost, 22 gained, p ≈ 1e-12) and not distinguishable from the summary plus another candidate's cache (p = 0.31). The same happens with caches that are harmless or helpful by themselves. Qwen's average cache costs nothing when it is the only message (+0.01 nats above), yet in front of the summary it takes the score from 168 to 70. Qwen's own cache for the right program scores 152 alone and 108 in front of the summary. In this arrangement any eight injected slots make Qwen read the following summary worse, so the hybrid result says little about whether the two kinds of message could be combined some other way.

## Limits

- One sender, one receiver, one benchmark, one scoring rule that ranks associations and does not test whether Qwen could write or run the program.
- Candidates come from a shared pool, so tasks are not independent. Intervals resample tasks only.
- The code bridge is calibrated on programs from the same benchmark family as the test, though on disjoint tasks. It shows that this simple ridge can work when the calibration text resembles the payload. It does not show transfer to other kinds of text, and it is not the upstream trained translator.
- Pretrained exposure of either model to MBPP is unknown.
- The English baseline is capped at 40 new tokens. About half the summaries (143 of 280) do not end in a full stop, which suggests they were cut off.
- Timing was not measured here.

## Replay

From the repository root, with the environment in `.venv` (see the top-level README):

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python interference/confirm.py
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python interference/followup.py

`confirm.py` took 48 minutes on this Mac with another job sharing the GPU; `followup.py` took 8 by itself. Both record their own source hash and the hash of the file they build on.
