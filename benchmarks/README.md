# Reproducing the measurements

The fastest check is `python results/recompute.py` from the repository root. It reads the released counts, checks that the prompt IDs match within a batch and verifies aggregate rates against the JSON summaries. Its inputs contain no raw prompts or generated text. A rate is total emitted tokens divided by the sum of synchronized wall times for the same method. A cycle includes one target-model verification pass. Batch throughput and single-user latency measure different things.

## Environment and data

The CPU reference in the repository root has no dependencies beyond Python 3.10+. These separate GPU scripts target the measured configuration, Windows x64 on one GeForce RTX 4070 Laptop GPU with 8 GiB VRAM, CUDA compute capability 8.9, PyTorch 2.7.1+cu118, NumPy 2.1.2, safetensors and tokenizers. The NVRTC loader uses CUDA 11.8 DLLs and temperature polling via NVML. Porting the loader and NVRTC target is required for other environments. Other applications sharing the GPU can influence timing.

Use a fresh checkout. These scripts create a local work directory ignored by Git. The following optional download step retrieves two public datasets and model files for three SmolLM2 checkpoints. Allow several GB and check the upstream model cards and terms first. No model weights are included in this repository.

```shell
python benchmarks/prepare.py --download-data --download-models
python benchmarks/smoke.py
```

For offline use, put [question.jsonl](https://github.com/hemingkx/Spec-Bench/blob/main/data/spec_bench/question.jsonl) and [test.jsonl](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl) in `benchmarks/work/inputs/`. Put config.json and model.safetensors under `benchmarks/work/models/{135M,360M,1.7B}/` and tokenizer.json under the 135M folder. Then run `python benchmarks/prepare.py` without download flags. Dataset hashes, model revisions and weight hashes are checked. Use [models.json](models.json) for pinned checkpoint URLs. See [Xia et al., Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.456/) for the benchmark.

The 480 first prompts are ordered in six blocks of 80. Use stripped plain text with no chat template, no truncation and no subsequent turns. The additional math set contains 160 questions drawn from 1,239 GSM8K test entries after excluding 80 normalized duplicates. The prompts have stable [indices and lengths](../results/prompts.csv). Results describe fixed-round verification with no early EOS stop. They do not measure answer accuracy or the complete multi-turn benchmark protocol.

## Run order

Run the commands below from the repository root, one GPU process at a time. The first command uses depth 3, 16 cycles, temperature 1, three seeds, modes 0–5, all requests and a KV capacity of 4,224 slots. The batch constructor keeps distinct cache slots per request. The full sequence of experiments can take hours on a laptop.

```shell
python benchmarks/bench.py spec 3 16 1 3 012345 0 4224
python benchmarks/sweep.py
python benchmarks/low.py
python benchmarks/validate.py hold
python benchmarks/validate.py ablate
python benchmarks/validate.py swap_target
python benchmarks/mathbench.py
python benchmarks/plainbench.py
python benchmarks/zero.py
python benchmarks/integrity.py
python benchmarks/sdpa_shapes.py
python benchmarks/aggregate.py
python benchmarks/extra.py
python benchmarks/breakdown.py
python benchmarks/replication.py
python benchmarks/queuecheck.py spec_audit sens_3_10_audit low_audit hold_audit ablate_audit swap_target_audit repeat_audit newmath_audit
```

Several runs resume completed batches. To make a fresh independent measurement use another clean work directory. Keep the original released CSV and JSON summaries under `results/` separate from the raw outputs under `benchmarks/work/results/`.

## Reading the data

| Study | Design |
|---|---|
| spec | 480 prompts, 3 seeds, 16 cycles, depth 3, T=1, normalized top-32 on both sides. The 59 length buckets hold 1–22 requests. |
| plain | Same bucket assignment and target model. 48 target-only samples per prompt and seed. Timed separately. |
| sens_* | Six groups of 8 prompts, one seed and 12 cycles. Depth 2–5 and temperature sweep at depth 5. The final number is ten times the temperature. |
| low and hold | Depth 5, T=0.3. Four new seeds on the same 48 prompts, then 3 seeds on 96 disjoint prompts from the original 480. |
| ablate | The same 96 prompts, depth 3, T=1, 12 cycles, three seeds. Includes recalibrated controls with exchange disabled. |
| swap_target | The same 96 prompts and 135M drafter with a 360M target. BF16 for both. An initial FP16 run was excluded in full after the audit found non-finite probabilities. |
| repeat and newmath | The initial 80 math prompts and 160 disjoint GSM8K prompts, 4 new seeds, 16 cycles, depth 3, T=1. |
| zero | Separate greedy diagnostic with deterministic top-two drafting and target argmax. No random exchange. |

All primary timings include drafting, verification and cache movement. They exclude model loading, prefill, CUDA graph capture, cooldowns and queueing. Seeds were shared within comparisons. Methods were run in shuffled or rotated order. Sequence lengths differ under sampling. Top-down arms also process inactive nodes in this fixed-shape backend. Each tree walk uses one warp per request.

`hybrid` is the integrated method, `ours` uses local exchange alone and `univer` is a local UniVer implementation. The `hybrid_raw` control removes the odds transform. The `tail` variant, when the leading normalized odds weight exceeds 0.999999, reserves 0.000001 for the tail in its original proportions. The default instead mixes in a small uniform component. The `gate` control reverts to UniVer at nodes where the untransformed draft's top probability is at least 0.5. These choices use draft information only. `no_swap_tree` retains the original paired proposal and corrects for the changed winner distribution, including incidental matches on fallback.

## Checks and limitations

- Timings are for local implementations. No original upstream service benchmark is represented by these numbers. A monitor timeout in the main study caused a restart from the last complete token checkpoint. The first 21 complete batch records were preserved unchanged.
- The released GPU driver adds a non-finite guard on logged internal probabilities outside the timed section. The original primary and sensitivity runs used sampled node audits, plus checks of positions, totals and request identities. The replacement BF16 study checked all logged internal positions. The packaged CUDA source removes unused helper routines. Smoke tests compare its candidate probabilities to the independent Python implementation.
- The subset and tree-law checks concern a mathematical probability rule. In the [greedy diagnostic](../results/deterministic_summary.json), 45 of 48 continuations agreed completely. All three first mismatches involved an exact top-logit tie on at least one side in FP16. Changing padded batch shape can affect numerical model evaluations. In [a six-prompt check](../results/integrity.json) all six same-shape neighbor replacements were stable. Changing padding length led to divergences for four.
- Qwen3.5-Base probabilities are supplementary, single-position results. The separate layer-staged runtime and its weight files are outside this release. The [version pins](../results/qmodels.json) and [probability summaries](../results/qresults.json) are included. In the latter file a key ends with temperature, support size and a full-target flag. The draft support stays restricted. No Qwen throughput or full-generation replication is claimed.
- The [auxiliary risk study](../results/regret.json), exact-law and guard diagnostics are supplemental summaries. They are not re-derived by the aggregate timing script. Every speed claim in the main table can be recomputed from the bundled measurement counts.
