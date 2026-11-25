# Approaching the primitive: research handoff

**Status: archived exploratory pilot 0.1.** The seven pilot files in this directory were recovered from the November 25, 2026 discussion “Compare Geometric Representations.” They are preserved byte-for-byte. The experiment is CPU-only, uses no external data or model API, and starts with a finite cyclic group, not a continuous manifold. The original conversation remains the place to continue the experiments; this repository records what can be inspected and rerun.

## The question

A model can improve by memorizing examples, learning a procedure, or discovering a representation that makes the procedure simple. Does its held-out loss fall as it learns a better representation? “Better” can mean at least three things:

1. **Metric fidelity:** how well distances and neighborhoods match a known reference.
2. **Computational fidelity:** whether the representation and learned operator preserve the moves, their composition, inverses, and identities.
3. **Predictive fidelity:** how close the predicted distribution is to the true distribution. Score expected cross-entropy in bits per outcome and perplexity as two raised to that score.

These can move independently. If the model's state Z is computed from X, and Y is conditionally independent of Z given X, H(Y|Z) − H(Y|X) = I(Y;X|Z). That gap measures task-relevant information lost through the representation, not its distance from a reference surface. In the toy world the oracle is known, so H(P,Q) = H(P) + KL(P‖Q) separates the observation noise from the predictive gap. Neither statement asserts that there is a unique geometry with minimum loss.

## What the comparison preserves

- Read [the pilot README](README.md) for methods, [the per-checkpoint CSV](results.csv) for measurements and [the run log](run.log) for final checkpoints. [The environment file](environment.txt) records the original runtime. The analytic test covers both invertible and collapsing windings.
- With 32 states, changing the encoding from x to kx mod 32 preserves the group action whenever k is coprime to 32. The three perfect rotation seeds learned k = 23, 3, and 21, not the canonical orientation. The even alternatives k = 10 and 26 collapse pairs. Similarity alignment can score an operationally equivalent encoding poorly; the pilot cannot say either metric or operational fidelity is the unique definition of knowledge.
- The lookup table is a memorization baseline, the free MLP is only one unconstrained model, and the rotation model was explicitly given the circular form and a composition rule. Distinguish a beneficial prior from spontaneous discovery. The comparison is not architecture- or parameter-matched; the decoder also doesn't match the uniform contamination channel. Perfect tested destinations are not the same as Bayes-optimal probabilities.
- In the original discussion, the empirical progression was Goodfire (a computation on a representation), then Hazy Research (transfer of a representation), then a test that neither establishes: transfer of the computation itself. Propose fitting R on disjoint anchors and checking whether R(F_A(x)) and F_B(R(x)) agree on held-out states and action compositions. Compare a similarity map to linear, allowed group-structure, and nonlinear maps, with shuffled and random controls. An alignment that matches a few states isn't necessarily an operator transfer.

## Next gate, not performed

Hold the underlying world fixed across independent model seeds. Match learning budgets where practical; use separate data for fitting, validation and final tests. Test both a transition-only observation channel and one that explicitly reveals the canonical metric. Add an oracle, a randomized transition control, and an invertible recoding with identical predictions. Separate genuine new actions, out-of-distribution trajectories and held-out compositions from mixed familiar-pair composition. Track metric distortion, excess held-out loss, and operation success over checkpoints and seeds before discussing change points or grokking. Extend from the circle to a two-period torus (commuting moves), then rotations about distinct axes on a sphere (noncommuting moves), then an unknown generator. Save seeds, configurations, raw results and a versioned visual export. Treat failures and null results as useful outcomes.

## Article and figures

The draft combines the bits/perplexity thread with neural geometry, following the manifolds article. One arc: coin and Shannon → clock and reusable rotations → different maps of one object → the toy world's three approximations → distance versus operational equivalence. The circle/π comparison is an analogy for changing coordinates, not a claim about predicting arbitrary digits or about a capability threshold. Figure concepts: probability sliders and bits; composed rotations; coordinate alignment of three maps; a mathematically exact dial with k = 1, 3, and 2; then real loss, geometry and generalization curves pulled directly from the CSV. Mark idealized dials and any hypothetical learning trajectory as illustrations. The pilot did not save per-state embeddings, so measured embedding plots would require a new export or a new run.

The article draft lives in the [site's separate draft branch](https://github.com/rsteth/rsteth.github.io/tree/draft/shape-of-uncertainty/learning-machines/shape-of-uncertainty). Research can proceed independently of the visual workshop.

## Primary sources

- Claude Shannon, [Prediction and Entropy of Printed English](https://languagelog.ldc.upenn.edu/myl/Shannon1950.pdf).
- Goodfire, [A Geometric Calculator Inside a Neural Network](https://www.goodfire.com/research/a-geometric-calculator). Intervention evidence in Llama 3.1 8B for the arithmetic/calendar mechanism; the clock diagram is idealized.
- Hazy Research, [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). Across the selected recall tests: median 41% cross-model transfer vs 55% self-swaps; chaining retains 99% of direct-transfer accuracy, 256 principal components retain 74% of full-map accuracy, and 18% of designated “dark memories” are recovered. These are different denominators. Metric similarity alone did not select good transfer layers.
- Huh et al., [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987).
- Balestriero and LeCun, [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302). The rotation equivalence depends on their conditions for paired views; it is not a general theorem about language or unique knowledge geometry.
