# Time against accuracy

The reason to send vectors instead of words is speed: a sender that skips writing skips the slow part. The earlier runs timed this once, on 48 tasks, against a summary capped at 40 tokens. This run asks the question properly on the 280 fresh tasks: what does each kind of message cost to produce, and how often does the receiver get the right answer from it?

Same task, same sets and same scoring rule as the [interference experiment](../interference/README.md). Nothing is chosen on the 280. The run had the GPU to itself, and the design in [sweep.py](sweep.py) was fixed beforehand. Results are in [sweep.json](sweep.json).

## What was compared

- **Words from the small model.** SmolLM2 writes a one-sentence summary, capped at 5, 10, 20, 40 or 80 new tokens.
- **Vectors from the small model.** SmolLM2's states go through the linear bridge (fitted on 96 other MBPP programs) into 2, 4, 8 or 16 cache slots. A separate bridge is fitted for each slot count, penalty chosen inside calibration.
- **A copy of the receiver as sender.** A second Qwen hands over its own cache, mean-pooled to 2, 4, 8 or 16 slots, or whole. It also writes summaries at 10 and 40 tokens.
- **No handoff.** Qwen reads the program itself.

Sender time is per program, one at a time, after discarded warm-up calls. It is split into *reading* (one forward pass over the program) and everything after, because a sender has often read the material already. Receiver time is per set of eight candidates, shown here per candidate.

Before anything else was trusted, four lanes had to reproduce the earlier run's scores, and did exactly: 8-slot bridge 117, 40-token summary 168, program as text 255, Qwen's own 8-slot cache 152.

## Results

Right first choice out of 280 (35 expected from guessing). Times are medians in milliseconds.

| Message | Right | Sender, total | Sender, after reading | Receiver, per candidate | Size |
|---|---:|---:|---:|---:|---:|
| **SmolLM2 → Qwen** | | | | | |
| Summary, 5 tokens | 41 | 115 | 91 | 20 | 22 B |
| Summary, 10 tokens | 91 | 189 | 165 | 21 | 40 B |
| Summary, 20 tokens | 121 | 378 | 353 | 29 | 71 B |
| Summary, 40 tokens | 168 | 681 | 656 | 35 | 134 B |
| Summary, 80 tokens | 160 | 663 | 638 | 52 | 156 B |
| Vectors, 2 slots | 61 | 50 | 26 | 18 | 56 KiB |
| Vectors, 4 slots | 88 | 46 | 21 | 18 | 112 KiB |
| Vectors, 8 slots | 117 | 50 | 25 | 18 | 224 KiB |
| Vectors, 16 slots | 91 | 57 | 32 | 18 | 447 KiB |
| **Qwen → Qwen** | | | | | |
| Summary, 10 tokens | 193 | 367 | 323 | 19 | 50 B |
| Summary, 40 tokens | 224 | 621 | 577 | 32 | 86 B |
| Own cache, 2 slots | 71 | 84 | 40 | 17 | 56 KiB |
| Own cache, 4 slots | 129 | 70 | 25 | 17 | 112 KiB |
| Own cache, 8 slots | 152 | 70 | 26 | 17 | 224 KiB |
| Own cache, 16 slots | 123 | 74 | 30 | 18 | 447 KiB |
| Own cache, whole | 255 | 64 | 20 | 29 | 1.4 MiB |
| **No handoff** | | | | | |
| Qwen reads the program | 255 | none | none | 78 | — |

Reading alone took SmolLM2 about 25 ms and Qwen about 44 ms. The 80-token cap rarely binds (summaries averaged 44 tokens under it), which is why its time matches the 40-token row. Shuffled controls for the bridge lanes scored 41, 25, 23 and 35.

## The three questions fixed in advance

**At the same sender time, which is better?** The vectors, clearly. Eight slots cost 50 ms and got 117 right. The closest summary in time is the 5-token one, which still took more than twice as long and got 41 (104 tasks won only by vectors, 28 only by the summary). Against the 10-token summary, at nearly four times the vectors' time, it is 117 to 91 (p = 0.02).

**How long a summary does it take to match the vectors?** Twenty tokens: 121 against 117, a tie (p = 0.77). That summary took 378 ms to produce, 7.6 times the vectors' 50 ms. Counting only what comes after reading, it is 353 ms against 25.

**Can identical instances skip words and lose nothing?** Yes. A second copy of Qwen handing over its whole cache scored 255, the same 255 tasks as Qwen reading the program, with scores equal to within rounding (largest difference 0.011 nats). The sender spent 64 ms, a tenth of what it spent writing a 40-token summary that scored 224 (p = 5e-5 for the difference). The receiver then needed 29 ms per candidate instead of 78.

## What else it shows

**Words still win on accuracy when there is time.** The 40-token summary beats the vectors 168 to 117. The vectors' case is speed, not quality.

**More slots made it worse, so the squeeze was not the limit I guessed.** The earlier write-up suggested that eight slots was the bottleneck. Going to 16 slots lowered the score for both the bridge (117 to 91) and Qwen's own cache (152 to 123), while raising the cost of the right program's message from about 0.1 to about 0.6 nats. Yet the whole, unpooled cache is perfect. The damage comes from mean-pooling keys and values, which makes entries unlike anything Qwen's attention normally sees, and more of them do more harm. A compression that keeps real cache entries, or one trained for the job, is the thing to try, not more averaged slots.

**The writer matters as much as the channel.** Qwen's own 10-token summary scored 193, far above SmolLM2's 40-token one (168) and above Qwen's own 8-slot cache (152, p = 0.0001). Between identical models, a few words beat a badly squeezed cache, and only the whole cache beats the words.

**On programs this short, a handoff only pays if the sender has already done the reading.** Qwen reading a program itself takes 78 ms and gets 255. The bridge route takes 50 + 18 = 68 ms end to end for 117. Even the lossless whole-cache route takes 64 + 29 = 93 ms. If the sender has already read the program for its own purposes, the extra cost drops to 25 + 18 = 43 ms for the bridge and 20 + 29 = 49 ms for the whole cache, against 656 + 35 for a 40-token summary.

## Limits

- Nothing in MBPP is too long for the receiver to just read (the median program is about 42 tokens), so the case where a handoff should pay most, long material or work the receiver would have to repeat, is not tested here.
- Timings are from one Mac and one run. Absolute numbers moved between runs (the 40-token summary took 473 ms in the first experiment and 681 ms here, during a 40-minute job), so trust the ratios more than the milliseconds. No network or serialization is included.
- The own-cache lanes copy the cache off the GPU and back, which a real same-machine handoff would not need; their after-reading times are an overestimate.
- The vectors are thousands of times larger than the text. The comparison assumes bandwidth is cheap.
- The bridge was fitted on other MBPP programs. Whether it works when fitted on other code is the subject of the [looser-translation experiment](../looser/README.md).
- The 280 tasks have now been scored in several experiments; nothing here was tuned on them.

## Replay

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python frontier/sweep.py

About 40 minutes with nothing else on the GPU. `--smoke` runs eight sets in about five minutes. The shared model code is in [lab.py](../lab.py), whose hash is recorded in the output.
