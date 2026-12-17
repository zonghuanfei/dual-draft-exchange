# What this release contributes

The object under study is a pair of **different tokens at the same prefix**, drawn with probability proportional to a product of weights. We give a concrete implementation that augments the target by the diagonal mass, balances a ranked winner distribution with sparse reversible exchanges, removes the diagonal and then calibrates acceptance. [Method and proof](method.md) describes the exact scope. Version 0.1.0 documents the derivation and experiments by Huanfei Zong. It makes no universal priority claim.

## What v0.2.0 adds

The [edge bound and certificate](certificate.md) concern the symmetric temporary-rank verifier and a sufficient test for a product-weight pair. Prior work already supplies optimality bounds, correction by a residual distribution, and conditional reach across prefixes. The edge lower bound depends on the independent rank and winner-only correction assumptions. The test combines a saturated set with a check of the two largest remaining ratios, then falls back to exchange. Its terminal guarantee fixes all upper-level choices. Inverse weighting, pruning unreachable nodes and choosing among multiple policies are not claimed as independent discoveries.

We use [shared model-forward optimizations](evaluation.md) for both verification methods and document precedents in SGLang, FlashInfer and PyTorch. Their implementation speedups are accounted for separately.

## Closest prior results

| Work | Relevant overlap and boundary |
|---|---|
| [Leviathan et al., ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html) and [SpecTr, NeurIPS 2023](https://arxiv.org/abs/2310.15141) | Distribution-preserving speculation and optimal transport with a membership objective predate this implementation. |
| [SpecHub, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1148.pdf#page=7) | Two proposals with a hub token. The product-weight law used here can omit the most likely token. |
| [Hu et al., ICLR 2025, revised v2](https://arxiv.org/pdf/2502.18779v2#page=5) | Conditional Poisson sampling and optimal acceptance bounds via prefixes. This release addresses realization of that bound for a specific two-token law. |
| [Khisti et al., ICLR 2025](https://arxiv.org/abs/2410.18234) | Two-stage selection and correction. A two-stage decomposition by itself does not distinguish this project. |
| [Global Resolution, ICLR 2026](https://arxiv.org/pdf/2511.15898#page=33) | General solver for optimal multi-draft verification and a discussion of extensions to sampling without replacement. No head-to-head comparison against its original solver is claimed. |
| [Traversal Verification, NeurIPS 2025](https://arxiv.org/abs/2505.12398) and [UniVer, NeurIPS 2026](https://arxiv.org/html/2605.04543v2#S4) | We use post-order verification and explicitly borrow the conditional prefix mechanism from UniVer. Our integrated comparison changes both the proposal law and the within-node verifier. |
| [Public note on successive proposals](https://github.com/infinityscroll/speculative-decoding-counterexamples/blob/main/verifier/THEOREM.md) | Prefix mass fitting and randomized grouping are close. The note concerns successive proposals, which have a different joint law. This is a public technical note. Its checked blob is 83829c17885ec959e59f4037611ec6773286fe80. |

Randomized ranking and sparse transport have broader antecedents in [dice-based winner selection](https://arxiv.org/pdf/1811.11417#page=22) and [martingale couplings](https://arxiv.org/pdf/1808.01390#page=19). Individual mathematical tools in this construction have precedents.

## Production code inspected

The following links identify specific revisions. This is an implementation comparison. The timing tables in this repository come from our common research backend.

- [DeepSeek DeepSpec](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/base_evaluator.py#L186-L260) uses a draft token at each proposed position and a clipped target-to-draft probability ratio. [DSpark](https://arxiv.org/pdf/2607.05147#page=7) uses confidence to schedule prefix length.
- [DeepInfer's interface](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/random_sampling.py#L44-L88) takes one proposed token per row. Its [reference sampler](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/random_sampling.py#L214-L285) already uses integer prefix differences and interval pairing to produce a correction after rejection. Its search tree indexes probability intervals. Our draft tree indexes continuations, and our rank transport acts on sibling winner probabilities.
- [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/1da0da08119020bf77895d1d75c191941e43dba5/cpp/tensorrt_llm/kernels/speculativeDecoding/dynamicTreeKernels.cu#L487-L505) and [SGLang](https://github.com/sgl-project/sglang/blob/b5a62454c03257e880a61107b6ae2df280e4cc89/python/sglang/kernels/jit/include/sgl_kernel/speculative/sampling.cuh#L67-L114) have paths using target probabilities to traverse siblings with a residual correction. These paths do not establish equivalence to the product-weight verifier.
- [vLLM](https://github.com/vllm-project/vllm/blob/da61df22d822ac5e9fd3acbf068bcbf783ecacee/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L171-L198) dispatches several verification strategies. The [block residual computation](https://github.com/vllm-project/vllm/blob/da61df22d822ac5e9fd3acbf068bcbf783ecacee/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L477-L540) also uses prefix information. This survey covers the cited paths only.

[Checked GitHub file identifiers](../results/code_sources.json) are provided for follow-up. None of the linked projects' code or model weights is bundled as part of our reference implementation.
