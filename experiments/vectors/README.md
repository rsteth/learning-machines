# 04 / Can LLMs talk to each other in vectors?

Measured experiment. Two small frozen models on a Mac hand work to each other as vectors instead of words. What got through, how fast, and where words still win.

Every number comes from running SmolLM2-360M-Instruct and Qwen2.5-1.5B-Instruct. The retrieval experiments use a pinned copy of MBPP; the route experiments in `single-model/`, `rosetta/` and `ambiguity/` use small graphs and maps their own scripts generate.

## Run

Unlike entries 01 to 03, this one needs Python, PyTorch and model weights.

- Python 3.11 and the packages pinned in [requirements.txt](requirements.txt).
- `python fetch.py` downloads the two models at pinned revisions, about 3.81 GB, and the pinned MBPP file. Neither is kept in Git.
- Run every command from this folder.

The first run:

    uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt   # optional; then use .venv/bin/python below
    python fetch.py
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 python run.py --n 48 --choices 8 --cal 96 --slots 8 --english-tokens 40 --seed 87 --out mbpp-stripped.json
    python make-viewer.py mbpp-stripped.json viewer.html
    open viewer.html

Each later experiment has its own command in its report, listed in the table below. No benchmark source or model output is executed.

## What is real or measured

| What you want | Where to start |
|---|---|
| Two frozen models, English vs. vectors vs. hybrid | [Results](RESULTS.md), method and commands above, [interactive viewer](viewer.html), [per-case scores](mbpp-stripped.json), [native-cache control](self-cache-diagnostic.json) |
| The first one-model continuous-thought probe | [Single-model notes](single-model/README.md), [results](single-model/result.json), [readout controls](single-model/readout-check.json) |
| The Rosetta checkpoint transfers | [Method and both runs](rosetta/README.md), [first run](rosetta/results.json), [fresh V2 run](rosetta/v2/results.json), [V2 interactive viewer](rosetta/v2/viewer.html) |
| Three-hop hard vs. soft state feedback | [Full rollout](rosetta/v2/rollout.json), with the headline comparison also in the V2 viewer |
| Why the translated cache failed, tested on 280 fresh tasks | [Report](interference/README.md), [confirmation run](interference/confirm.json), [follow-up](interference/followup.json) |
| Two plausible checkpoints: one symbol vs. soft packet vs. short list, and a receiver trained to read each | [Report](ambiguity/README.md), [results](ambiguity/results.json), [trained adapter](ambiguity/adapter.json), [longer training](ambiguity/adapter-long.json), [its control](ambiguity/adapter-long-soft.json) |
| Time against accuracy: summaries of several lengths vs. vectors, and a copy of the receiver as sender | [Report](frontier/README.md), [results](frontier/sweep.json) |
| Looser translations: a bridge fitted on other code, some layers only, soft tokens, a bridge trained on the receiver's loss | [Report](looser/README.md), [results](looser/bridges.json), [unplanned comparisons](looser/posthoc.json) |
| Reproduce from pinned inputs | [Dependencies](requirements.txt), [model and data fetch](fetch.py), [pinned MBPP revision](mbpp.revision), and the run commands in the experiment READMEs |

- **Dataset.** Google Research sanitized MBPP at revision `431d68437ec3689c6e0b9b01c1b0c58e50acd57d`, recorded in [mbpp.revision](mbpp.revision). The first run uses 48 tasks and the later retrieval experiments 280, each with eight candidates.
- **Seeds.** The first run uses `--seed 87`. The later experiments fix their seeds in their scripts.
- **Environment.** One Apple Silicon Mac and the package versions in requirements.txt. On this Mac the experiment uses MPS float16, about 3.81 GB of weights on disk; CPU fallback uses float32. Timings are from one Mac and one run.
- **Results.** The result files sit beside each report.

## Assumptions

The reports say what each experiment does and does not show. The first run holds these fixed:

- **Sender**: HuggingFaceTB/SmolLM2-360M-Instruct, a smaller member of their sender family, frozen.
- **Receiver**: Qwen/Qwen2.5-1.5B-Instruct, the original coordinator, frozen. This is a useful small interpretability specimen: normal architecture, explicit layers and two KV heads.
- **Data**: Google Research sanitized MBPP pinned in mbpp.revision. We treat code strictly as text and use closed-set source selection, not code correctness. Identifier normalization renames local variables, functions and arguments and removes literal docstrings; some attributes, imported and unbound names, constants and lexical cues remain.
- **Bridge fit**: 96 generated generic text/code passages, not sampled from MBPP and no task labels. Segment each model's tokenizer output proportionally in eight slots. Fit an affine ridge layerwise from the sender's hidden states to the receiver's pre-RoPE keys/values on the same passages. Apply Qwen's own RoPE at positions 0–7 and seed native attention caches in 28 layers. There is a fitted bridge, not a natural shared coordinate system or no-calibration transfer.
- **Evaluation**: 48 reproducibly selected MBPP tasks, each with eight shuffled candidates (one labeled source, seven from the same pool). Every dialect sees the same candidate sets. Rank using Qwen's mean task-token negative log-likelihood. Test is past the adapter's calibration split, but pretrained-model exposure to MBPP is unknown. Prompt NLL ranks associations, not proof the receiver can generate or execute a correct algorithm.
- **English**: greedy summary by the sender (40 new tokens max). **Pure vector**: no sender-side words generated or passed; the receiver still reads the task description in English. **Hybrid**: the same English summary after the same eight vector slots. Not an equal-byte or equal-time comparison.
- **Controls**: raw code provides a strong reference; word overlap and no message are simple baselines; shuffled vectors use a different candidate's cache; English plus mismatched vectors checks whether any added cache has the same effect. Confidence intervals are provisional paired task-resampling intervals on this small shared distractor pool, not evidence of general performance.

## Website integration

The page is entry 04 of Learning Machines, at [stethem.com/learning-machines/vectors/](https://stethem.com/learning-machines/vectors/). Its words and drawings live outside this repo. The page quotes figures from the reports and result files in this folder and loads nothing from here when it runs.

## Sources and license

- **Models.** [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), both Apache-2.0. `fetch.py` downloads them; no weights are stored here.
- **Data.** MBPP, from Jacob Austin and others, [Program Synthesis with Large Language Models](https://arxiv.org/abs/2108.07732), 2021, released under CC BY 4.0. Task descriptions and programs from it, with identifiers normalized, appear in `mbpp-stripped.json`, `smoke.json` and `viewer.html`. Those three files are not covered by this repository's MIT license; see the [third-party notices](../../THIRD_PARTY_NOTICES.md).
- **Prior work.** [Neuralese Swarms](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms) reported a very different 64-slot trained anchor with strengths on code retrieval and weaker results on factual retrieval and code synthesis. [Constellation](https://github.com/frnsco/constellation) uses frozen sensory encoders, a calibrated ridge bridge and continuous tokens for text-model perception. Its reported zero gradient steps are not zero calibration. It does not demonstrate two-way text-to-image latent communication.
- **Everything else here**, code, reports and result files, is MIT licensed with the rest of the repository.
