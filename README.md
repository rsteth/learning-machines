# Learning Machines

Small, self-contained experiments for understanding machine learning. Mechanics, evidence and series standards live here. The companion website serves the finished articles and owns the site-specific controls. Generated article prose and layout are not edited in either public checkout; ask the author for the current authoring source.

## Studies

1. [What is a token?](experiments/tokens/README.md) — text, token IDs, a card of notes for each piece and the next piece.
2. [Attention and memory](experiments/attention-memory/README.md) — how much does a model need to keep?

3. [How many dimensions does a movement need?](experiments/manifolds/README.md) — rigid bimanual constraints, cost fields and a fitted skill representation.

4. [Can language models speak in shapes?](experiments/vectors/README.md) — two frozen models hand work to each other as vectors instead of words. A measured experiment.

Studies 1 to 3 require Node.js 18 or newer, with no dependencies or model downloads. Study 4 needs Python 3.11, PyTorch and about 3.8 GB of model weights; its [README](experiments/vectors/README.md) has the commands.

```sh
npm test
npm run experiment:tokens
npm run experiment
npm run experiment:manifolds
```

Studies 1 to 3 are teaching illustrations, not actual model experiments or benchmarks. The token study includes verified tokenizer examples; everything after the token IDs is hand-authored, and each number is computed from the step before it. Study 4 is a measured experiment: its numbers come from running real models, and its README gives the dataset, seeds, environment and results. Future measured experiments should do the same and be labelled separately.

Each experiment gets its own folder, runnable entry point, assumptions and sources, and the teaching illustrations have tests. No shared framework is required.

Every entry follows the [standards](STANDARDS.md) for its page and for its folder here.

## Historical drafts

The `draft/shape-of-uncertainty` branch archives the early cyclic-world pilot associated with the separate website draft. Its series numbering predates the published list above: it is evidence, not the current article index or a continuation plan. Use the current research handoff before extending the work.

## License

Original mechanics, tests, synthetic fixtures and documentation are [MIT licensed](LICENSE). The three copied upstream JSON snapshots retain Apache-2.0 licensing, and the three files in study 4 that carry MBPP task text retain CC BY 4.0; all six are explicitly excluded from MIT. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution, license texts and provenance.
