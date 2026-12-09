# What goes down the wire? · First Mac result

SmolLM2-360M → Qwen2.5-1.5B, frozen models, 48 identifier-normalized MBPP tasks with eight matched candidates each. This was a two-model adaptation of Neuralese Swarms, using a smaller donor, eight slots and a ridge bridge calibrated on 96 unrelated passages. Chance is 6/48 in expectation. The raw-code reference gives Qwen the candidate itself, rather than measuring communication.

| Path | Top-1 | MRR |
|---|---:|---:|
| Raw code | 45/48 (93.8%) | .965 |
| English from SmolLM2 | 27/48 (56.3%) | .721 |
| Hybrid | 12/48 (25.0%) | .428 |
| Vectors alone | 8/48 (16.7%) | .353 |
| Word overlap | 6/48 (12.5%) | .352 |
| Shuffled vectors | 3/48 (6.3%) | .298 |
| English + shuffled vectors | 15/48 (31.3%) | .474 |
| No message, tied ranks broken by candidate position | 3/48 (6.3%) | .274 |
| **Diagnostic: Qwen’s own eight-slot cache** | **27/48 (56.3%)** | **.693** |

**Conclusion.** A real zero-word sender-to-receiver path ran, but the pilot did not reproduce the strong cross-model retrieval reported upstream. Vectors beat their shuffled control on this sample (8 wins vs 3 among discordant tasks), but the difference is uncertain at this size; the vector path also essentially tied word overlap on MRR. The hybrid was worse than English alone (12 vs 27), and it did not beat English with deliberately mismatched vectors. Don’t treat this hybrid as better just because it is more inspectable.

**What broke?** Compressing Qwen’s native cache to the same eight slots also lost accuracy relative to raw code, but held at 27/48, much better than the translated cache’s 8/48. This points at the cross-model adapter, donor capacity or its calibration as additional bottlenecks. It does not isolate which. The best next test holds these cases fixed as diagnostic only, fits a continuation-trained bridge with no benchmark data, and evaluates at K=8/16/64 on a fresh preregistered pool, with the native-cache ceiling retained.

**Cost.** Mean sender-side encode plus adapter time: 71 ms per candidate for vectors versus 473 ms for English generation, about 6.6× faster on this run. Calibration took 8.5 s and is not counted. The translated uncompressed FP16 cache is 224 KiB per candidate versus 132 bytes of English on average, not a smaller payload. No network, serialization, or deployment latency was measured. Baseline NLL scoring medians over eight candidates were 101 ms (vector), 187 ms (English), 183 ms (hybrid).

**Reader view.** Open viewer.html in a browser. Switch dialects, then pick any of the same 48 cases to see the actual English, vector slot RMS, ranked candidates and true source. A heatmap is an inspection aid; its colors don’t translate the vector into words.

[Upstream Neuralese Swarms](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms) · [Google Research MBPP source](https://github.com/google-research/google-research/tree/master/mbpp) · Exact MBPP commit in mbpp.revision; models, hashes, and per-case evidence in mbpp-stripped.json.
