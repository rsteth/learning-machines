# Continuous working memory: one-model smoke test

Research question: does feeding one frozen model its own continuous state at the next position improve on matched extra compute? This is a frozen, no-training probe inspired by [Coconut](https://arxiv.org/html/2412.06769v2), not a reproduction of its trained curriculum.

Frozen Qwen2.5-1.5B-Instruct reuses the prior pilot's pinned local weights. We used 48 synthetic 8-node directed cycles (16 examples each of two, three and four moves), randomized start and surface order, eight candidate answers. The true route is generated from the graph and kept outside all main prompts. Each comparison requests the final node with the same suffix and restricted eight-way readout. One latent step is the last hidden vector fed into the next input position after rescaling its RMS to the model's token embedding RMS. No token is decoded between latent steps. Every four-step lane has the same cache length at readout. The direct lane uses none; its compute is not matched. No weights are fitted.

| Condition | Correct / 48 |
|---|---:|
| Direct answer | 3 |
| Four filler-token steps | 2 |
| Four generated text tokens | 6 |
| Four self-fed latent vectors | 4 |
| Four norm-matched random vectors | 3 |
| Correct full route supplied (readout control, not problem solving) | 41 |
| Correct endpoint supplied with different prefix (format sensitivity check, not matched) | 10 |

Chance expectation is 6/48 in the main eight-choice task. Neither the latent loop nor the restrictive text baseline showed reliable reasoning under this setup. The supplied-path check shows the answer readout responds strongly to a correctly formatted path. The endpoint-only variant responded much less, so prompt format still matters. Do not infer that continuous reasoning does not work; this model was not trained or calibrated for recurrence, and four greedily generated tokens are not a strong verbal chain-of-thought baseline. Random-vector and filler controls matter because any added position provides extra transformer computation and changes positional context.

Next test: use a readable, fixed one-label-per-hop textual baseline and include a one-hop difficulty rung where it works; preregister an independently generated graph family and hold it out. Teach a small feedback adapter, holding the model frozen, on known intermediate path states or a gradual text-to-vector curriculum. Compare same positions against text, fixed filler, and norm-matched noise. Probe for the correct node after each step or intervene by swapping two states on matched graphs; probing alone does not show a faithful reasoning transcript.

To replay, use the prior pilot environment, with HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. From the experiment root run python single-model/run.py then python single-model/check.py. Results include per-example predictions, generated synthetic tokens in the text arm only, and activation magnitudes. No user data, cloud inference, or external chain-of-thought transcripts are involved.
