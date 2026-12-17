# Reproducing the third release

## Start with the measurements

From the repository root, these checks use Python 3.10+ and the standard library. Keep assertions enabled.

~~~shell
python -m unittest discover -s tests -q
python results/recompute.py
python results/recompute_v2.py
python results/recompute_v3.py
~~~

The last command recomputes the paired timing and yield ratios, verification microbenchmarks, CPU and CUDA solver comparisons, and consistency of the solver checks. The files under results/v3 contain no raw prompts, model weights, per-token text, or generated text. Each of the 1,920 rows in probabilities.npz contains normalized draft weights q and aligned target masses p on the 32-token support. The remaining demand is one minus the row sum of p. There are four consecutive blocks of 480 rows in the order listed in inputs.py. Numeric row indices align with the benchmark.

## CPU checks from probabilities

Use an isolated environment with Python 3.12, NumPy, SciPy and Numba. From the repository root, the following scripts create their own outputs in the current directory without changing the archived measurements.

~~~shell
python benchmarks/v3/compare_exact.py
python benchmarks/v3/check_shift.py
python benchmarks/v3/support_bound.py
python benchmarks/v3/time_exact.py
~~~

The first compares an LP, contracted flow, prefix optimum, direct plan, and projection plan. The second uses an independent rank-matrix LP and creates node_reference.npz for the optional CUDA measurement. The third uses exact integer elimination for the support dimension. The fourth recompiles and times the CPU implementations. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 to reproduce the single-thread setup. Runtime varies across environments. See [stationary kernels and assumptions](../../docs/stationary.md).

## Optional GPU scripts

The optional backend is the Windows CUDA 11.8 NVRTC / compute 8.9 setup in the [v2 guide](../v2/README.md). The scripts reuse that backend and place generated CUDA files under benchmarks/work/temp/v3. Each script runs in a separate process. Model reproduction requires a supported local GPU and the inputs and checkpoints prepared following the v2 guide. The frozen-node test only needs the numerical inputs from check_shift.py and the GPU dependencies.

~~~shell
python benchmarks/v3/profile_node.py
python benchmarks/v3/replicate.py qwen
python benchmarks/v3/replicate.py smol
python benchmarks/v3/terminal.py qwen
python benchmarks/v3/terminal.py qwen --reverse
python benchmarks/v3/terminal.py smol
python benchmarks/v3/terminal.py smol --reverse
~~~

The timing replay uses the original full binary tree, depth three, temperature one and top-32. The per-network KV capacities are 4,096 for Qwen2.5 and 4,224 for SmolLM2. The plan files prescribe batch, seed and assignment order. Each family uses 480 first turns, the three original seeds and one new seed, with 16 cycles per request. Two seeds run each method first within each batch. The two-method repeat uses no terminal certificate. Compare output counts with the repeat_prompt_counts files.

The terminal ablation uses the different 72-prompt, 12-cycle, optimized backend from v2. Run the normal schedule before the reversed schedule. In both, the first three internal nodes use ordinary exchange, zero-reach nodes are skipped everywhere, and only parents of leaves may use a certificate. Methods are prune (skip only), last_ratio (simple), and last (full). The reversed pass checks that the branch logs match the first pass. The compiled log files and raw trajectories stay in the ignored work directory. Use an empty work/results/v3 directory for a new timing session. The scripts resume completed batches when previous files are present.

## Interpreting the counters

The primary comparison includes the original all-method experiment. The two-arm repeat separately reports matching original seeds, the additional seed, and their union. Never add the original and repeated runs to increase the number of independent prompts. The main manuscript table uses unweighted seed means and sample standard deviations. Aggregate TPS divides all emitted tokens by summed synchronous seconds.

In results/v3, old_pairs and all4_pairs are the paired batch counts and timers. The prompt_counts files support per-task reaggregation. Terminal CSV files keep both timing passes, while walk CSV files contain the locked first-tree repetitions. The aggregate JSON records include a conditional-run summary and a frozen-input coverage summary. Controls and exact solvers are local implementations. The sufficiency condition concerns the given two-token proposal. The local timing results cannot be interpreted as total generation speedups.