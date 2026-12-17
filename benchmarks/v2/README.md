# Reproducing the extension

## Start without a GPU

From the repository root, Python 3.10+ is sufficient for the first three commands.

```shell
python -m unittest discover -s tests -v
python -m examples.certificates
python results/recompute_v2.py
```

For a separate dense implementation, install NumPy in your own environment and run `python benchmarks/v2/proof_check.py`. It enumerates unordered pairs and subset bounds on 3,500 synthetic cases and saves `cert_check.json` under `benchmarks/work/results/v2`. The [published counts](../../results/v2/cert_check.json) are provided for comparison. The package tests exercise both direct and fallback plans.

## Optional local GPU reproduction

The scripts target [the original Windows environment](../README.md), a single RTX 4070 Laptop GPU, NVML, CUDA 11.8 NVRTC, compute capability 8.9, PyTorch 2.7.1+cu118, NumPy 2.1.2, safetensors and tokenizers. The optional model audit also requires Transformers with Qwen2 support and the `dtype` argument. The DLL loader and compiler flags are hardware specific. Keep Python assertions enabled. Use a clean checkout, run scripts as separate processes, and keep all local data in the ignored `benchmarks/work` directory.

### Prepare inputs

These optional steps download several GB of public models and data. Check the upstream terms first. The first step prepares the original SmolLM2 inputs. The second adds pinned Qwen2.5 Instruct checkpoints, HumanEval prompts and the planned execution orders. Both tools also work with files supplied locally if download switches are omitted. See [Qwen model revisions and hashes](config/qwen.json) and [the task configuration](config/task.json).

```shell
python benchmarks/prepare.py --download-data --download-models
python benchmarks/v2/prepare_more.py --download-data --download-models
```

For Qwen alone use `python benchmarks/v2/prepare_more.py --only qwen --download-data --download-models`. For SmolLM2 alone run the original preparation step, then `python benchmarks/v2/prepare_more.py --only code --download-data`. The HumanEval workflow takes only the function prompt and task ID. It neither runs completions nor scores tests.

### Run the panels

| Command, from repository root | Output under benchmarks/work/results/v2 |
|---|---|
| `python benchmarks/v2/qfull.py` | `qfull.jsonl`, Qwen2.5, 480 first turns, six speculative methods and autoregressive decoding |
| `python benchmarks/v2/equal.py` | `equal.jsonl`, 164 HumanEval inputs with a fixed delivery of 128 tokens |
| `python benchmarks/v2/compare_fast.py 1 0` | `tuned.jsonl`, six configurations with SmolLM2 |
| `python benchmarks/v2/qcompare.py 4 0` | `qtuned.jsonl`, six Qwen2.5 configurations and first-tree replays |
| `python benchmarks/v2/ablate_router.py` | `ablate_router.jsonl`, four matched Qwen2.5 policies |
| `python benchmarks/v2/measure.py` | `probe.json`, isolated SmolLM2 stage timings |
| `python benchmarks/v2/qprobe.py` | `qprobe.json`, isolated Qwen2.5 stage timings |
| `python benchmarks/v2/qaudit.py` | `check_*.json`, optional Transformers comparison |

The two numbers select the backend level and cache-reuse switch used for each family. Keep them fixed for these schedules. Partial JSONL logs resume by completed batch. Use a fresh work directory if you change seeds, models or policies. Do not publish raw logs. They contain generated token sequences. The engine writes two temporary generated CUDA sources under this directory, ignored by Git.

After completing the five JSONL runs, export counts and recompute the main comparisons locally. The stage probes are optional. These commands do not overwrite the published counters.

```shell
python benchmarks/v2/export_counts.py
python results/recompute_v2.py benchmarks/work/results/v2/counts
```

## Reading the code

- [frozen_control.cu](frozen_control.cu) is the measured pre-routing control, with line endings normalized and trailing spaces removed. The source test checks regenerated kernels under the same normalization. [router.py](router.py) inserts [certificate.cuh](certificate.cuh) and the zero-reach shortcut. Modes 4, 12, 13, 14 and 15 correspond to ordinary exchange, pruning, terminal, full and basic ratio policies. [localcost.py](localcost.py) replays identical candidate trees.
- [qfull.py](qfull.py) uses the unmodified control with `hybrid` for cross-layer exchange and `no_swap_tree` for matched recalibration. The suffixes `0` and `F` in the six-configuration panel denote original and optimized backends.
- [fuse.cu](fuse.cu) and [qfusebuild.py](qfusebuild.py) provide shared implementation optimizations. [Measurement definitions and precedents](../../docs/evaluation.md) keep these separate from verification.
- The aggregate stage, request, batch and audit counts can be rebuilt from local runs. [certificate_coverage.csv](../../results/v2/certificate_coverage.csv) is a separate historical diagnostic on saved prefixes. Use the live-node counts in the six-configuration panel to assess actual coverage.

Stochastic paths, GPU scheduling and floating-point execution affect measured yields and times. A regenerated timing table is expected to vary. All distributional statements condition on the supplied post-truncation probabilities.
