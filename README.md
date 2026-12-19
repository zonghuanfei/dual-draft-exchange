# Dual Draft Exchange

**Conditional Path Allocation for Multi-Draft Speculative Decoding**

[English preprint](paper/PI-en.pdf) · [中文预印本](paper/PI-zh.pdf) · [Figures](paper/README.md) · [MIT code license](LICENSE) · [Software citation](CITATION.cff)

A draft model proposes distinct tokens. The verifier needs the probability of accepting each token in **the observed set**. For a product-weight set law (conditional Poisson sampling, CPS), PI obtains that row from a weighted path. It passes conditional means to the next level of the draft tree.

[Derivation](docs/method.md) · [Experiments and data](docs/experiments.md) · [NumPy reference](dual_draft/path.py) · [CUDA implementation](benchmarks/cuda/verify.cu)

![For the pair {1, 3}, the first child can use at most one quarter of the incoming probability. Passing the conditional mean increases the next-depth hit probability from 29/32 to 1.](paper/figures/en/Fig1-conditional-averaging-en.svg)

In Section 4.3, visiting branch 1 first gives a strict gain at the next depth. Reversing the order gives the same result for both policies. These probabilities condition on a particular pair and order. They do not measure decoding speed.

## Reproduce the results

From this directory, with Python 3.10 or newer, run

~~~sh
python reproduce.py
python checks/strict_gain.py
python checks/common_minimizer.py
~~~

These commands use the standard library. The first writes the four tables and depth profiles under `work/tables/`. The other two check Section 4.3 and the equality condition in Appendix A.5 using exact fractions. No network, weights or GPU are needed. For the numerical tests, including the independent linear programs, run

~~~sh
python -m pip install ".[check]"
python checks/all.py
~~~

## Use the verifier

~~~python
from dual_draft import allocate, next_depth

# Equal CPS weights, target probabilities (1, 2, 3)/6, observed tokens 0 and 2.
node = allocate([1, 1, 1], [1, 2, 3], [0, 2])
print(node.mass)     # [0.1875, 0.8125]
print(node.reach)    # [0.1875, 1.0]

children = [([1, 3], [1, 0], 1), ([1], [1], 1)]
print(next_depth(node, children))  # 1.0
~~~

Token IDs are zero-based. To sample candidates, call `proposal(raw_draft, k)` once for the benchmark weights, then pass those weights to both `draw_cps` and `allocate`. A prepared `PathPlan` can answer additional queries at the same prefix. See the [three-token example](examples/three_tokens.py).

## What the method provides

* **Conditional allocation.** Adjacent prefix slacks and density gaps define a path. Two directional recursions and a scan produce the branch probabilities for one observed set. The verifier uses O(n log n + nk) preprocessing, O(n + k) per prepared query and O(n + k) space for n supported tokens and k proposals. The reference sampler has its own O(nk) table.
* **Conditional averaging.** Integrating the auxiliary interval preserves the expected current hit. For fixed sibling order, fixed child laws and quotas, fresh child draws and one-step optimal child verifiers, the attainable expected next-depth hit rate can only increase or stay unchanged. This is a local result.

The optimal CPS acceptance value and prefix reduction are due to [Hu et al.](https://arxiv.org/abs/2502.18779v2). The conditional tree framework follows [Traversal](https://arxiv.org/abs/2505.12398) and [UniVer](https://arxiv.org/abs/2605.04543v2). The contribution here is the construction for observed CPS sets and the effect of its integrated allocation on the next depth. The [successive-proposal construction](https://github.com/infinityscroll/speculative-decoding-counterexamples/blob/main/verifier/THEOREM.md) concerns a different set law.

## Measured comparisons

Table 1 uses the same depth-three, 15-position budget and the same forward path within each comparison. Changes are relative to the named method in the same run group.

| Draft → target | Batch | Tokens/cycle vs RRSw | Decode tokens/s vs RRSw | Tokens/cycle vs UniVer | Decode tokens/s vs UniVer |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Instruct 0.5B → 1.5B | 16 | +5.70% | +7.60% | +1.91% | +2.44% |
| SmolLM2 135M → 1.7B | 16 | +8.07% | +9.04% | +4.15% | +6.00% |
| Qwen2.5-Instruct 0.5B → 1.5B | mixed | +5.42% | +3.13% | +1.50% | +1.35% |

Measurements use an RTX 4070 Laptop GPU and separately renormalized top-32 distributions. They compare complete proposal and verification methods. The matched CPS controls in Table 2 isolate allocation. The five temperature and topology settings in Table 3 include a low-temperature case where PI trails UniVer in yield. See [protocol and replay](docs/experiments.md) for all four tables.

The installable package exposes the verifier in `dual_draft`. The repository also includes research data, checks and optional device code. Version 0.6.0 adds the bilingual preprints, vector figures and exact checks. The verifier, public API and benchmark observations are unchanged from v0.5.0.
