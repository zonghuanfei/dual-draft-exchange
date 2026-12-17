# What changes when a verifier changes?

The numbers below come from single-GPU measurements on a GeForce RTX 4070 Laptop with 8 GiB. Run `python results/recompute.py` for the original counters and `python results/recompute_v2.py` for the added panels. These are local implementations of the comparison methods. Use the [original protocol](../benchmarks/README.md) and [extension guide](../benchmarks/v2/README.md) for details.

## Two model families on the same 480 questions

Each Spec-Bench item contributes its first turn. The six groups contribute 80 prompts each. Each speculative method runs 16 cycles at temperature 1 with each of three seeds. The full binary tree has depth three. Both models use separately renormalized top-32 predictions. Yield includes one target token per cycle. Throughput divides total emitted tokens by the sum of synchronized decoding times, excluding prefill.

| Draft → target | UniVer yield | Exchange yield | Relative yield | UniVer tokens/s | Exchange tokens/s | Relative throughput |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 135M → 1.7B, FP16 | 2.9824 | 3.0504 | +2.28% | 552.88 | 568.68 | +2.86% |
| Qwen2.5 Instruct 0.5B → 1.5B, BF16 | 3.4283 | 3.4696 | +1.21% | 535.78 | 537.99 | +0.41% |

Qwen2.5 gained 293, 350 and 309 accepted tokens at the three depths. Its throughput changes across seeds were +1.84%, +0.69% and −1.25%. The aggregate yield increase is easier to detect than the time difference. Qwen3.5 in the original release was evaluated only on single positions.

![Additional tokens at each depth in the SmolLM2 experiment](figures/Fig3_depth_en.svg)

![The six task groups for SmolLM2](figures/Fig4_tasks_en.svg)

## Isolating the exchange

The UniVer comparison changes both the proposal law and the verifier. To isolate the exchange, keep the proposal law, rank order and tree mechanism, remove the off-diagonal flows, then recompute acceptance and correction. Both arms count a hit through correction. Generated histories can diverge.

| Target | Prompts × seeds × cycles | Off | On | Yield change | Throughput change |
|---|---:|---:|---:|---:|---:|
| SmolLM2 1.7B | 96 × 3 × 12 | 2.8608 | 3.0333 | +6.03% | +4.39% |
| SmolLM2 360M, BF16 | 96 × 3 × 12 | 3.1024 | 3.2960 | +6.24% | +10.66% |
| Qwen2.5 1.5B | 480 × 3 × 16 | 3.3464 | 3.4696 | +3.68% | +3.21% |

![Paired exchange ablation for both SmolLM2 targets](figures/Fig5_ablation_en.svg)

## Isolating the certificate

Use 12 questions per group, 12 length batches, three seeds and 12 cycles. The first experiment freezes the first tree and model scores of each batch and seed. The baseline already skips zero reach. For each policy and group, take the median of five event timings, each divided by 32 consecutive calls. Average equally over 36 groups. Timings include state restoration and diagnostic writes. The full model forward pass is excluded.

| Rule | µs/batch | Time vs pruning | Groups faster | Certified nodes in separate decoding run | Decoding tokens/s |
|---|---:|---:|---:|---:|---:|
| Ordinary exchange | 99.33 | +12.39% | 7/36 | — | — |
| Prune only | 88.38 | baseline | — | 0 | 469.23 |
| Terminal only | 74.13 | −16.12% | 32/36 | 3,963 | 479.64 |
| All layers, ratio | 73.96 | −16.32% | 32/36 | 6,059 | 474.40 |
| All layers, saturated set | 76.14 | −13.85% | 31/36 | 6,751 | 472.26 |

The last two columns come from an independent four-policy run on the same optimized Qwen2.5 backend. Every arm visits 18,144 potential internal nodes. Terminal switching gave +2.22% measured throughput over pruning, including 50 more emitted tokens in these samples. The [terminal guarantee](certificate.md) concerns expectation. It gives no reason to predict a positive yield difference. The full test certifies more nodes than the ratio test but takes 2.95% longer in the replay.

## Fixed delivery length

On all 164 [HumanEval](https://github.com/openai/human-eval) prompts with three seeds, SmolLM2 runs one request at a time. Each method delivers 62,976 tokens. A request stops at the first completed cycle reaching 128 tokens, without early EOS stopping. All overshoot is timed. No generated code is executed. This measures decoding efficiency, with no functional-correctness estimate.

| Rule | Total target cycles | Mean ms per request | Delivered tokens/s |
|---|---:|---:|---:|
| UniVer | 18,371 | 1,141.32 | 112.15 |
| Exchange | 18,100 | 1,122.31 | 114.05 |

## Shared backend engineering

An independent six-configuration run uses the same 72 questions. The two timings of a repeated configuration belong to separate experiments. Keep each comparison within its original run.

| Method and backend | SmolLM2 tokens/s | Qwen2.5 tokens/s |
|---|---:|---:|
| Original UniVer | 411.99 | 417.31 |
| Original exchange | 418.87 | 419.87 |
| Optimized UniVer | 441.35 | 473.64 |
| Optimized exchange | 447.86 | 464.86 |
| Optimized exchange with pruning | 437.94 | 474.56 |
| Optimized exchange with pruning and all-layer full test | 448.97 | 479.16 |

Changing the backend alone benefits UniVer by 7.13% and 13.50%, and exchange by 6.92% and 10.71%. With the optimized backend held fixed, the last row beats optimized UniVer by 1.73% and 1.17%. Each comparison has one seed in the opposite direction. The original math and low-temperature checks remain in the [first release](../README.md).

Independent batch-size-eight measurements put verification and state write at 0.29% and 0.23% of a full cycle. A local reduction in that component alone cannot explain several percentage points of overall speed. See [stage medians](../results/v2/stages.csv) and [the branch audit](../results/v2/branch_checks.csv).

We treat the shared changes as implementation work. Public examples include [SGLang RoPE and cache writes](https://github.com/sgl-project/sglang/blob/19c51fe2fafd582ab4f0b29d7696b1fa08f17419/python/sglang/jit_kernel/rope.py#L81-L116), [PyTorch normalization](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L59-L126), [FlashInfer gated activation](https://github.com/flashinfer-ai/flashinfer/blob/84fb433aaec9ef3e978fbb7874c729257626d599/flashinfer/activation.py#L90-L104) and [SGLang candidate selection](https://github.com/sgl-project/sglang/blob/353cd07596b68f63ee188a786f4db17154b89a0f/python/sglang/srt/models/dflash.py#L191-L214). Kernel layouts and rounding can differ.

## Checks and data

The [counter files](../results/v2/) omit prompts, token sequences, model weights and local paths. For synthetic tests on supports of size 2 through 8, 2,820 of 3,500 cases passed the sufficient test. On passing cases the maximum marginal error was below 5.56 × 10⁻¹⁶ and the maximum hit-rate discrepancy against an exhaustive subset bound was below 4.45 × 10⁻¹⁶. These case counts describe the test generator. In the six-configuration experiment the full policy certified 5,781 of 12,689 live SmolLM2 nodes and 6,751 of 14,125 live Qwen2.5 nodes. Dense CPU checks of those 12,532 nodes gave maximum absolute error below 10⁻¹⁵.
