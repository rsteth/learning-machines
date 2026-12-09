# Ambiguity: two plausible checkpoints, and a clue only the receiver has

An earlier draft of the article ended by proposing this test. A sender is unsure between two nodes. The fact that settles it lives on the receiver's side and arrives after the handoff. A sender that hands over one symbol may have picked the node the receiver has no use for. Does a soft packet, weights over the eight named nodes rendered as one mixed token embedding, keep both in play? And does it do anything that a short list of candidates does not?

Earlier Rosetta runs could not answer this. There the sender was told its node and a fitted probe read the label back, so the packet was a letter in all but name. Here nothing is fitted, no label is typed into the sender, and no temperature is applied.

## Setup

- **Receiver's map.** A six-entry dictionary over the nodes A to H, in the dictionary-lookup prompt that passed the gate in Rosetta V2. Two candidates, X and Y. In the *both* cell each is a key; in *x_only* and *y_only* just one is. The right answer is the value of the heaviest candidate that is a key. The receiver is always frozen Qwen2.5-1.5B with an eight-way readout.
- **Stage A, receiver alone.** Weights set by hand: w on X and 1 − w on Y for eleven values of w, on the same 64 maps per cell in every lane.
- **Stage B, end to end.** The sender (Qwen or SmolLM2) reads its own dictionary, in which the key appears twice with two different values in shuffled order. Its packet is its own next-token distribution over the eight node tokens. Which of the two values is a key on the receiver's map is random and unknown to the sender. 96 map pairs.

| Lane | What crosses | Positions | Receiver passes |
|---|---|---:|---:|
| hard | the heavier candidate as one token | 1 | 1 |
| soft | the weights, as one mixed embedding | 1 | 1 |
| soft, top two mixed evenly | the sender's top two, weights discarded | 1 | 1 |
| list | "X or Y" as text, heavier first | 3 | 1 |
| list, check then look up | the same two names; the receiver is first asked yes/no whether the first is a key | 1 + 1 | 2 |
| controls | uniform weights (floor); weights moved one coordinate (wrong lexicon); the valid candidate named (ceiling) | | |

## Protocol

Prompts were developed on separate dev maps (24 per cell; the probes and their output are in [dev/](dev/README.md)) and the design was fixed in the `DESIGN` block of [fork.py](fork.py) before any test map was scored. The block records what changed during development, including one prediction that turned out wrong on dev. A text gate was checked on the test maps before any soft lane was scored: the plain lookup at least 75% wherever the named candidate is a key, and the check-then-look-up list at least 75% in every cell and order. It passed (83% to 98%). Results are in [results.json](results.json).

Two things learned during development shaped the lanes, and both held on the test maps:

- **A plain "X or Y" does not make this receiver fall back.** Six wordings were tried. In each, Qwen followed the first key and was right only a third to a half of the time when that key was missing.
- **The receiver does not know that it does not know.** Asked to look up a key that is not in its dictionary, it still answers, with a median top probability of 0.55 to 0.62 on the test maps (0.995 when the key is there). So "ask again if unsure" never fires on confidence alone. A direct yes/no membership question does work (342 of 384 on the test maps), and that is what the two-pass lane uses. One correction to the record: the `DESIGN` note in `fork.py` says the abandoned confidence rule scored 46-54% on dev when the first key was missing; the dev logs show 33-54% across the two prompts. The script is left as run because its hash is recorded in the results.

## Stage A: what the receiver does with a mix

Answers out of 64. In *x_only* the right answer is always X's value; in *y_only* always Y's.

| Weight on X | 0.02 | 0.1 | 0.25 | 0.4 | 0.45 | 0.5 | 0.55 | 0.6 | 0.75 | 0.9 | 0.98 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Both are keys: answers X's value | 1 | 1 | 1 | 1 | 9 | 36 | 57 | 64 | 64 | 63 | 63 |
| Only X is a key: correct | 9 | 9 | 9 | 12 | 26 | 50 | 61 | 62 | 62 | 62 | 62 |
| Only Y is a key: correct | 62 | 62 | 62 | 61 | 60 | 49 | 24 | 11 | 8 | 8 | 7 |

For comparison, in the cells where only one candidate is a key: the uniform-weights floor answers the valid key's value 10 and 14 times; a single token naming the *missing* key scores 9 and 7; the single-pass list with the missing key first scores 22 and 28; check-then-look-up scores 53 to 60 in every cell and order.

**The receiver reads a mix as its heavier ingredient.** Outside a band of about five points either side of even, the mixed embedding behaves exactly like the token for the heavier candidate. When that candidate is not a key, the lighter one is not recovered: 7 to 12 of 64 with up to 40% of the weight on the valid candidate, which is the floor. The curve in the first row is monotonic and crosses one half near w = 0.5, so the weights do set the answer, but as a step. Magnitude beyond rank carries nothing here.

**An even mix does keep both in play.** At w = 0.5 the receiver's own map picked the valid candidate 50 and 49 times out of 64 (77%), in one position and one pass, where one symbol naming the wrong candidate got 9 and 7.

Rescaling the mix to the norm of a real token changed no count in the table. Moving the weights one coordinate along the lexicon left every cell at or below the floor.

## Stage B: with the sender's own uncertainty

| | Qwen as sender | SmolLM2 as sender |
|---|---:|---:|
| Packet entropy, bits (mean) | 0.48 | 1.41 |
| Weight on the runner-up candidate (median) | 0.07 | 0.05 |
| Top two are the two true candidates | 93 / 96 | 29 / 96 |
| Top choice is the first-listed entry | 52 / 96 | 6 / 96 |
| Top choice is a key on the receiver's map | 43 / 96 | 41 / 96 |

Correct final answers out of 96, and in brackets the cases where the sender's top choice was *not* a key on the receiver's map:

| Lane | Qwen → Qwen | SmolLM2 → Qwen |
|---|---:|---:|
| Ceiling: the valid candidate named | 93 (52/53) | 93 (54/55) |
| List, check then look up (two passes) | **90** (51/53) | 46 (11/55) |
| Soft, top two mixed evenly | 68 (35/53) | 38 (13/55) |
| List, single pass | 65 (24/53) | 46 (10/55) |
| Soft, the sender's own weights | 49 (8/53) | 49 (11/55) |
| Hard, one symbol | 49 (8/53) | 47 (8/55) |
| Floor: uniform weights | 14 | 14 |
| Wrong lexicon order | 11 | 10 |

- **The sender's own soft packet was the hard symbol.** With Qwen sending, the two lanes got the same 49 cases right (the receiver's answer differed on 2 of 96 trials, neither of them changing the score). Qwen did hold both candidates: 99.6% of its weight was on the true pair. But the runner-up had a median weight of 0.07, and only 5 packets in 96 put 0.4 or more on it. Stage A says that is not enough.
- **Mixing the top two evenly recovered most of the wrong picks, at a cost.** 35 of 53 right instead of 8 where the sender's top choice was not a key, and 33 instead of 41 where it was. Net 68 against 49 (28 gained, 9 lost, p = 0.003).
- **Two names and one extra question beat every vector.** Check-then-look-up scored 90, three short of the ceiling (p = 0.25 against it), and beat the even mix (24 against 2 discordant, p ≈ 1e-5).
- **Across models, the failure was upstream.** SmolLM2 named the last-listed entry 78 times in 96 and had the true pair as its top two only 29 times. No handoff format can pass on a candidate the sender never held; the ceiling shows the receiver was fine.

## What this does and does not show

Against the three criteria written down before prompt development:

1. *Soft beats one symbol where the heavier candidate is not a key.* No, for any unequal weights, and so not for the packets the senders actually produced. For an exactly even mix it came out at about three in four (50 and 49 of 64), which sits on the 75% bar and is not clearly over it.
2. *The weights do something.* Only as rank. The response is a step at one half.
3. *Soft can at best tie a short ordered list.* It did worse than the list once the list was given a second pass, and about the same as the single-pass list (68 against 65).

Limits: eight single-token node names, one-step lookups, one frozen 1.5B receiver, one way of rendering the packet (a mix of input embeddings at one position). A receiver trained to read mixed inputs, or a packet injected deeper than the input layer, might behave differently. The text lanes depend on prompt wording; the single-pass list failed under the six wordings tried, which does not mean no wording works. The sender's uncertainty came from one device, a duplicated key. Stage B's SmolLM2 column is mostly a measurement of SmolLM2 on that device.

The "soft" state used here, a probability-weighted mix of token embeddings, is the construction in [Soft Thinking](https://arxiv.org/abs/2505.15778) (Zhang et al., 2025).

## Follow-up: a receiver trained to read the message

The limits above ended with a guess: a receiver trained to read mixed inputs might behave differently. [adapter.py](adapter.py) tests that, with the two-pass list (90 of 96) as the bar to clear. Results are in [adapter.json](adapter.json).

**What is trained.** Every weight of Qwen stays frozen. The trainable part is a soft prompt of 16 vectors placed between the worked examples and the receiver's dictionary (initialised from the sentence " If two keys are given, use the first one that is in the dictionary."), plus a copy of the eight node embeddings used to render the key slot. That is 36,864 numbers. Three lanes share this setup and differ only in what fills the key slot:

- **soft**: one position, the packet's weights times the trained node table. The primary lane.
- **soft, re-rendered**: the same, plus a small network on the log of the weights, so the adapter may redraw the packet instead of taking the blend as given (137,280 numbers).
- **list**: the two top names as text, heavier first, drawn from the same trained table. This is the fair comparison: the short list given the same training.

**Training.** 400 steps of 8 freshly generated maps, loss on the eight-way answer, target the value of the heaviest candidate that is a key. Training weights are lopsided on purpose (the runner-up's median share is 12.5%) because real senders give the runner-up about 7%. A checkpoint is kept every 80 steps and chosen on dev maps from a separate seed. The step count was set by the clock: a step takes about 1.5 seconds on this Mac. The design, including what each outcome would mean, was fixed in the script's `DESIGN` block before the test maps were scored. The test maps are the ones [fork.py](fork.py) saved, scored once.

**Bars.** The untrained lanes were re-scored in the same script (float32 instead of fork.py's float16). With Qwen sending they reproduce exactly: 49, 49, 65, 68, 90, 93. With SmolLM2 sending one count moves by one (single-pass list 47 against 46).

### Stage B, the senders' own packets

Correct out of 96, and in brackets the cases where the sender's top choice was not a key on the receiver's map.

| Lane | Passes | Qwen → Qwen | SmolLM2 → Qwen |
|---|---:|---:|---:|
| Ceiling: the valid candidate named | 1 | 93 (52/53) | 93 (54/55) |
| **Trained, list** | 1 | **93** (50/53) | 55 (15/55) |
| Untrained, list with check then look up | 2 | 90 | 46 |
| Untrained, top two mixed evenly | 1 | 68 (35/53) | 38 (13/55) |
| Untrained, list | 1 | 65 (24/53) | 47 (11/55) |
| Trained, soft re-rendered | 1 | 57 (14/53) | 51 (12/55) |
| **Trained, soft** | 1 | **52** (13/53) | 48 (13/55) |
| Untrained, soft | 1 | 49 (8/53) | 49 (11/55) |
| Untrained, one symbol | 1 | 49 (8/53) | 47 (8/55) |

### Stage A, weights set by hand

Correct out of 64 where only X is a key, by the weight on X. The right answer is always X's value.

| Weight on X | 0.02 | 0.1 | 0.25 | 0.4 | 0.45 | 0.5 | 0.55 | 0.6 | 0.75 | 0.9 | 0.98 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Untrained, soft | 9 | 9 | 9 | 12 | 26 | 50 | 61 | 62 | 62 | 62 | 62 |
| Trained, soft | 9 | 9 | 16 | 26 | 32 | 40 | 44 | 48 | 61 | 63 | 63 |
| Trained, soft re-rendered | 18 | 20 | 29 | 45 | 51 | 58 | 59 | 61 | 62 | 62 | 62 |
| Trained, list (X named second below 0.5) | 64 | 64 | 64 | 64 | 64 | 63 | 63 | 63 | 63 | 63 | 63 |

The mirror cell (only Y is a key) gives the same picture: with 10% on the valid candidate, 11 for trained soft, 17 for re-rendered, 63 for the trained list.

### What it shows

Against the outcomes written down beforehand:

- **Trained soft did not reach the two-pass list. It stayed at the single symbol.** 52 of 96 against 49 untrained (6 trials gained, 3 lost, p = 0.5). Its dev accuracy was flat from step 80 to step 400. The pre-registered reading for this run is that a soft prompt did not teach this receiver to read a blend. A later control with four times the training softens that: see the last subsection.
- **The trained list cleared the bar in one pass.** 93 of 96, the ceiling, and 50 of 53 where the sender's first choice was not a key. That is level with the two-pass list (5 gained, 2 lost, p = 0.45) with one pass instead of two, and far above the untrained single-pass list (65; 29 gained, 1 lost). Training fixed what prompt wording could not: the receiver now falls back to the second name by itself.
- **So the short list was enough, and training was what it needed.** The same 37,000 trained numbers that could not make a blend readable made two names fully readable (42 trials to 1 between the two trained lanes).
- **Does the trained reader recover a candidate with 10% of the weight?** Not from a blend: 9 of 64 for trained soft, which is the floor, and 20 of 64 when the adapter may redraw the packet. (The longer run below changes that second figure.) From two names: 64 of 64.

The re-rendering lane is a partial exception. It moved the receiver's switch point: with 40% of the weight on the valid candidate it found it 45 times in 64, against 12 untrained. But real senders put about 7% there, and at 10% it was still mostly lost. In stage B it gained little (57 against 49; 11 gained, 3 lost, p = 0.06). Its chosen checkpoint was the last one and dev accuracy was still rising (0.68 at step 80, 0.83 at step 400), so that run was cut off before it levelled out. The next section gives it four times as long.

With SmolLM2 sending, every lane is limited by the sender, which had the true pair as its top two on only 29 of 96 maps. The trained list still did best there (55).

### Longer training for the re-rendering lane

This run was not in the plan. It was added after the result above, because that lane had been cut off while still improving. [adapter_long.py](adapter_long.py) trains the same lane from the same seeds for 1,600 steps instead of 400, with a checkpoint every 160 steps chosen on the same dev maps. The step count and the selection rule were fixed before it started, and it was run once. Results are in [adapter-long.json](adapter-long.json). The first 400 steps repeat the earlier run exactly (dev 0.72 at step 160 and 0.83 at step 400 in both). Dev accuracy then kept rising to 0.94 at step 1,440, the checkpoint chosen. The plain soft lane was not extended at this point, because its dev accuracy had been flat from step 80. The next subsection extends it.

| Stage B, Qwen → Qwen | Passes | Right, of 96 | Where the sender's top choice was not a key |
|---|---:|---:|---:|
| Trained, list (400 steps) | 1 | 93 | 50/53 |
| Untrained, list with check then look up | 2 | 90 | 51/53 |
| **Trained, soft re-rendered, 1,600 steps** | 1 | **85** | 42/53 |
| Untrained, top two mixed evenly | 1 | 68 | 35/53 |
| Trained, soft re-rendered, 400 steps | 1 | 57 | 14/53 |
| Untrained, soft | 1 | 49 | 8/53 |

Stage A, correct out of 64, by the weight on X:

| Weight on X | 0.02 | 0.1 | 0.25 | 0.4 | 0.45 | 0.5 | 0.55 | 0.6 | 0.75 | 0.9 | 0.98 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Only X is a key | 49 | 63 | 64 | 63 | 63 | 63 | 63 | 63 | 63 | 63 | 63 |
| Only Y is a key | 64 | 64 | 64 | 64 | 64 | 64 | 63 | 63 | 63 | 60 | 47 |
| Both are keys: follows the heavier | 64 | 60 | 55 | 41 | 33 | 37 | 43 | 50 | 57 | 61 | 64 |

**With enough training, one vector in one position did carry both candidates.** 85 of 96, against 49 for the untrained packet (38 gained, 2 lost) and 68 for the untrained even mix (p = 0.003). It kept all 43 trials where the sender's first choice was right, and recovered 42 of the 53 where it was not. With the usable candidate at only 10% of the weight, which is about where real senders put it, the receiver found it 63 and 60 times out of 64. At 2% it still found it 49 and 47 times. The untrained receiver's figure was 9.

**It is level with the two-pass list and behind the trained list.** 85 against 90 for two names and a follow-up question (5 gained, 10 lost, p = 0.3), in one pass instead of two. The trained list, with a quarter of the training, is still ahead at 93 (1 gained, 9 lost, p = 0.02).

**The gain has a price.** When both candidates are keys the receiver should follow the heavier one. The untrained receiver did that as a clean step. This one is unsure near an even split: 41 of 64 with a 60/40 split and 55 of 64 at 75/25. It learned to keep the runner-up in play and lost some of its grip on which came first.

**What crossed is not the plain blend.** In this lane the adapter sees the eight weights and a small trained network redraws them as one input vector, added to the blend. The message is still eight numbers rendered in a single position, with no word chosen. Comparisons with this run were all made after seeing it ([adapter_contrasts.py](adapter_contrasts.py)).

### The same longer training for the plain blend

The run above compared a redrawn packet at 1,600 steps with a plain blend at 400, so it could not say whether the redrawing network or the extra training did the work. [adapter_long_soft.py](adapter_long_soft.py) gives the plain soft lane the same 1,600 steps, seeds, data and selection rule. It was decided after the result above and run once. Its script states what each outcome would mean: the mid-80s would say the extra training was what mattered, and staying near 52 would say the learned rendering was. Results are in [adapter-long-soft.json](adapter-long-soft.json). Chosen checkpoint: step 1,440, dev accuracy 0.86 (0.94 for the redrawn packet).

| Stage B, Qwen → Qwen, one pass | Right, of 96 | Where the sender's top choice was not a key |
|---|---:|---:|
| Trained, soft re-rendered, 1,600 steps | 85 | 42/53 |
| **Trained, plain soft, 1,600 steps** | **70** | 28/53 |
| Untrained, top two mixed evenly | 68 | 35/53 |
| Trained, plain soft, 400 steps | 52 | 13/53 |
| Untrained, soft | 49 | 8/53 |

Stage A for the plain blend at 1,600 steps, correct out of 64, by the weight on X:

| Weight on X | 0.02 | 0.1 | 0.25 | 0.4 | 0.45 | 0.5 | 0.55 | 0.6 | 0.75 | 0.9 | 0.98 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Only X is a key | 11 | 26 | 47 | 60 | 60 | 62 | 63 | 64 | 64 | 64 | 64 |
| Only Y is a key | 64 | 64 | 64 | 64 | 64 | 60 | 59 | 58 | 54 | 24 | 14 |
| Both are keys: follows the heavier | 63 | 63 | 61 | 55 | 46 | 27 | 41 | 51 | 63 | 63 | 63 |

**The answer is in between.** The plain blend did learn with more training: 70 against 52 at 400 steps (20 gained, 2 lost, p = 0.0001). So the earlier flat dev curve was not a ceiling, and the "did not teach this receiver to read a blend" reading of the 400-step run was too strong. But it stopped well short of the redrawn packet at the same training (85; 17 trials to 2, p = 0.0007), and it is no better than simply mixing the top two evenly with no training at all (68, p = 0.9). Both the extra training and the learned rendering contributed.

**Stage A shows where the difference is.** Training moved the plain blend's switch point from an even split down to roughly a quarter: with 25% on the usable candidate it was found 47 and 54 times out of 64 (9 and 8 untrained). At 10%, where real senders put the runner-up, it was found 26 and 24 times, against 63 and 60 for the redrawn packet. A blend with nine parts of one token to one of another stays hard to tell from the one token; a network that can redraw the weights does not have that problem.

Limits: the adapter is trained on this one task and these eight names. It is a task-specific prompt and rendering, not a general ability to read vectors. One seed. The model's own weights stay frozen. A packet injected deeper than the input layer, or a receiver with trainable weights, is still untested. Both longer runs were unplanned and the trained list was not given the same extra steps, though it was already at the ceiling of 93.

## Replay

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python ambiguity/fork.py
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python ambiguity/adapter.py
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python ambiguity/adapter_long.py

The first took 28 minutes on this Mac with another job sharing the GPU. It picks the prompt on dev maps, checks the gate on the test maps with text lanes only, and writes a no-run record instead of results if the gate fails. The second took 44 minutes with the GPU to itself and reads the maps and packets the first one saved. The third took 44 minutes, and its plain-blend control (`adapter_long_soft.py`) 43.
