# Sparse rank exchange for two distinct draft tokens

**Huanfei Zong (宗焕斐)** · Technical note 01 · 17 December 2026 · Version 0.1.0

[中文技术报告 · PDF](docs/technical-note-zh.pdf) · [中文说明](docs/README.zh.md) · [Method and proof](docs/method.md) · [Benchmarks](benchmarks/README.md) · [MIT license](LICENSE)

A small model proposes two different next tokens. How often can we keep one of them while sampling from the target model's distribution? This repository implements a direct solution for a particular distribution over candidate pairs. It also tests the solution inside a binary speculative decoder.

![An exactly enumerable three-token example. Both methods output the same distribution. Rank exchange raises the probability of reusing a draft from five sixths to one.](docs/pair.svg)

In the example the pairs AB, AC and BC are equally likely. Always taking the higher-ranked token initially leaves A without a win. Correcting the output law can then put A back on a trial where the proposals were B and C. Randomizing the ranks prevents that miss. The example is small enough to enumerate by hand. A uniform tie-breaking rule also solves this particular example.

## Try it locally

The reference needs Python 3.10 or newer and uses only the standard library. From the repository root run

```shell
python -m examples.three_tokens
python -m unittest discover -s tests -v
python results/recompute.py
```

The first command prints exact three-token probabilities. The second checks finite cases against all subsets and tests sampling. The third recomputes reported aggregate rates from per-batch timing and per-prompt token counts. None downloads a model.

```python
from random import Random
from dual_draft import build_plan, odds_weights, propose

rng = Random(7)
q = odds_weights([0.50, 0.30, 0.20])  # optional, used on both sides
a, b = propose(q, rng)
# The target is evaluated after proposing. Token 3 is outside draft support.
plan = build_plan(q, [0.10, 0.45, 0.35, 0.10])
token = plan.sample(a, b, rng)
print((a, b), token, plan.optimum)
```

The reference uses local token indices. Map both models to a common vocabulary first. Supply positive proposal weights on the draft support and append any other target masses at the end. The final entry returned by `plan.conditional(a, b)` is a virtual parent rejection. Its mass is zero at the root. For a tree, consult the [conditional rule](docs/method.md).

## Measurements

The primary experiment used SmolLM2-135M and SmolLM2-1.7B on an RTX 4070 Laptop. It covers the first prompt of each of 480 Spec-Bench items, three seeds, 16 verification cycles per request, temperature 1 and a full binary tree of depth 3. Each model used a separately normalized top-32 distribution. All verifiers were implemented in the same local backend.

| Method | Tokens per cycle | Aggregate decode tokens/s |
|---|---:|---:|
| Target alone | 1.0000 | 407.28 |
| Vanilla RRSw | 2.8166 | 525.01 |
| Traversal | 2.8617 | 530.29 |
| Hu Greedy | 2.9397 | 547.26 |
| UniVer | 2.9824 | 552.88 |
| Local exchange | 3.0042 | 560.59 |
| Exchange with UniVer's cross-level rule | **3.0504** | **568.68** |

Three different comparisons answer different questions.

- **Does the exchange step help?** On a matched 96-prompt, three-seed subset it raised yield by 6.03% and throughput by 4.39% over disabling exchange with recalibrated correction. The three yield gains were 7.08%, 4.85% and 6.15%.
- **Does the combined method improve on UniVer?** The main run gained 2.28% in yield and 2.86% in throughput. On the 96-prompt run yield rose 1.75% but throughput fell 1.63%. There is no uniform wall-time guarantee.
- **How much does the whole speculative pipeline help?** The main configuration delivered 1.396× the throughput of the separately timed target-only baseline. That comparison includes drafting, tree verification and cache reuse.

An additional BF16 run with a 360M target and the 135M drafter improved yield by 1.98% and throughput by 2.39% over UniVer on 96 prompts. An earlier FP16 run failed a numerical check and was excluded in full. See the [replacement measurements](results/swap_target_summary.json).

[Full totals](results/summary.json) · [Batch records](results/batch_counts.csv) · [Ablations](results/ablate_summary.json) · [Replication](results/replication.json)

## Scope

At low temperature the fixed-head baseline is competitive. At temperature 0.3 on 96 further prompts the combined method was 2.79% slower than UniVer. On 240 distinct math questions the equally weighted yield difference was −0.14%. Qwen3.5 results are single-position probability calculations only. See [protocol and limitations](benchmarks/README.md).

The output law is preserved in exact arithmetic for the chosen target distribution. The top-32 test concerns a truncated distribution. Floating-point model execution can vary with batch shape. Matching the law does not require identical random continuations.

## Attribution

This release documents the diagonal-mass reduction, sparse symmetric rank construction, post-conditioning correction and GPU experiments implemented here. The acceptance bound, conditional Poisson sampling and the UniVer framework have prior literature. [Related work](docs/related-work.md) separates these contributions. This is a preliminary technical report. The repository establishes what is released under this version, without asserting priority over all equivalent constructions.

Source code is available under the [MIT license](LICENSE). Upstream datasets, model checkpoints and third-party libraries retain their own terms. See [CITATION.cff](CITATION.cff) for citation metadata.
