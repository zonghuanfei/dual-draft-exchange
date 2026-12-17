# Changes

## v0.3.0 — Stationary ranks and paired timing

- Extend the tight support bound to common stationary rank kernels for n ≥ 3 under the stated correction rule.
- Add two rank-change objectives, exact-solver controls, a GPU comparison, and frozen numerical inputs.
- Separate terminal ratios from saturation handling in matched full decode and locked-tree measurements.
- Repeat both 480-prompt comparisons with balanced timing order and an additional seed. Keep earlier experiments distinct.
- Preserve the public reference API and MIT license.

## v0.2.0 — Sparse exchange, tight edge count and sort-free verification

The original two-token construction now comes with a matching worst-case edge bound in the specified symmetric rank class and a sufficient test that skips sorting on eligible prefixes. Terminal-only switching leaves expected tree yield unchanged when earlier levels are fixed.

- [Read the proof and the worked example](docs/certificate.md). Run `python -m examples.certificates` and `python -m unittest discover -s tests -v` without a GPU.
- [Inspect the extended comparisons](docs/evaluation.md). Across 480 prompts, exchange improved tokens per cycle by 2.28% on SmolLM2 and 1.21% on Qwen2.5 against the local UniVer implementation. The fixed-proposal ablation isolates the contribution of exchange.
- The terminal test reduced **verification and state-write time by 16.12%** against an already-pruned baseline in matched replay. An independent four-policy Qwen2.5 run measured **2.22% higher decoding throughput** against pruning alone. Timing and sampled trajectories both affect the second number.
- [Recompute the results](results/recompute_v2.py) from the added counters. The release also supplies the GPU experiment scripts, fixed-length HumanEval comparison, bilingual SVG figures and shared backend controls. Kernel fusion is an implementation detail.

The Python API adds `build_routed_plan` and `RoutedPlan`. The original `build_plan` and `propose` interfaces are unchanged.

## v0.1.0

[Initial release](https://github.com/zonghuanfei/dual-draft-exchange/releases/tag/v0.1.0) with the [four-page Chinese technical note](docs/technical-note-zh.pdf), reference algorithm, original tests and benchmarks.
