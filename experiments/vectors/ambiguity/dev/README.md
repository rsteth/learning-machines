# Development record

Prompt development for `fork.py`, in the order it happened. Everything here used the dev seeds only (`dev_a` 7101, `dev_b` 7303; 24 maps per cell). No test map was scored until the design in `fork.py` was fixed.

| Probe | What it tried | What it showed |
|---|---|---|
| 1 | The first two prompts ("rule", "plain"), single-pass list, soft at nine weights, both senders | The list follows its first key (33–50% when that key is missing). Soft follows the heavier candidate except at an even mix. |
| 2 | Four more list wordings with five worked examples ("or", no stated rule, "else", "then") | Same in every wording. |
| 3 | Finer weights (0.45, 0.55), a norm-matched mix, an even mix of the sender's top two, and a two-pass list that asks again when the receiver's top probability is under 0.5 | The confidence rule failed (33–54% when the first key is missing): the receiver is confident about keys it does not have. Norm-matching changed no count. |
| 4 | A yes/no membership question in three wordings | The four-example wording was right 131 times in 144 with no help. (The "keys" wording was perfect but had the script list the keys, so it was not used.) |
| 5 | The final lanes: two-pass list using the membership question | Gate lanes at 79–100% on dev in both prompts; "shots" chosen on the higher total. |

The `.py` files are the probes as run and the `.log` files are their printed output. Probes 1 to 3 were written against earlier versions of `fork.py` and no longer run against the final one; they are kept as a record. The logs for probes 1, 4 and 5 were copied from the terminal output of those runs, with two long per-item lists left out.
