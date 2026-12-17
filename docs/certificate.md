# Sparse exchange, a tight edge bound and a sufficient test for skipping the sort

[Construction and optimality](method.md) · [Reference](../dual_draft/certificate.py) · [CUDA test](../benchmarks/v2/certificate.cuh) · [Measurements](evaluation.md)

## 1. A conditional allocation for the pair that was actually drawn

Let $q$ be positive and normalized on $n$ tokens. Draw two tokens independently and condition on their being distinct. Each ordered pair $(i,j)$ has probability $q_i q_j/Z$ for $i\ne j$, where $Z=1-\sum_i q_i^2$. The normalized target $p$ may extend beyond this support. A hit means that the output is one of the two proposed tokens, including any match through correction.

The [construction](method.md) adds the repeated-token mass back to the target, $p'_i=Zp_i+q_i^2$. Sort by $p'_i/q_i$, assign a temporary rank to each token, then let donors fill earlier deficits in queue order. Each flow defines one symmetric off-diagonal entry and its transpose. The proof shows that the diagonal remains nonnegative. Subtract the repeated-token mass after integrating the winners. This gives the two conditional probabilities and the residual needed by a tree verifier. The known single-step optimum is the benchmark for this construction.

![From the auxiliary target to the conditional allocation](figures/Fig2_construct_en.svg)

## 2. Why the worst case needs exactly n − 1 exchange edges

**Scope.** Token identities and ranks are in bijection after any initial relabeling. A symmetric nonnegative matrix $M$ has row sums $q$. Each candidate independently draws a temporary rank from its row divided by its weight. Higher rank wins and the first draw wins ties. Acceptance depends on the winner alone, with an independent draw from the normalized deficit on rejection. Count a positive off-diagonal pair once as an undirected edge. We count neither CUDA operations nor edges of arbitrary optimal-transport solvers.

**Upper bound.** Each positive queue match exhausts at least one donor or receiver. With at most $n$ active vertices, at most $n-1$ matches suffice. See the [full argument](method.md).

**Matching lower bound.** For every $n\ge4$ take $q_i=1/n$ and set

$$
g=\frac{1}{n(n-1)},\qquad \varepsilon=\frac{g}{2n},\qquad
p_1=\frac{1}{n}-(n-1)\varepsilon,\qquad
p_i=\frac{1}{n}+\varepsilon\quad (i>1).
$$

For a nonempty proper set $A$ of size $m$, the mass of pairs entirely inside it is $m(m-1)g$. Uniform target mass exceeds this by $m(n-m)g\ge1/n$. The perturbation in $p(A)$ has magnitude at most $(n-1)\varepsilon$. All subset inequalities therefore permit a hit probability of one, attained by the construction.

Let $v$ be the winner law before correction. If $v\ne p$, there is a surplus token $i$ and a deficit token $j$. We have $v_i>p_i\ge1/n-1/(2n^2)>2g$. The pair $\{i,j\}$ has mass only $2g$. Thus $i$ can win without $j$ being present. On this event a rejection followed by correction to $j$ has positive probability. Perfect reuse requires $v=p$.

Suppose the exchange graph is disconnected. Let $A$ be a proper component and $B$ its ranks. A draw with token in $A$ lands in $B$ and conversely. Before conditioning on distinctness the two ranks are independent and uniform, so rank $k$ wins with probability $(2k-1)/n^2$. Removing repeated-token draws and conditioning gives

$$
v(A)=g\left(\sum_{k\in B}(2k-1)-|A|\right).
$$

This is an integer multiple of $g$. So is $|A|/n$, while $p(A)-|A|/n$ equals either $-(n-|A|)\varepsilon$ or $|A|\varepsilon$. Its magnitude is strictly between zero and $g$. This contradicts $v=p$. Connectivity requires at least $n-1$ edges. The lower bound is for this class and the worst case, even though other distribution pairs may need very few exchanges.

Run `python -m examples.certificates` for four witnesses. The [tests](../tests/test_certificate.py) check connectivity and the edge count from 4 to 32.

## 3. When the allocation can skip sorting

At a prefix reached with probability $t$, let $x_i=t p_i$ and place the remaining mass $1-t$ on a virtual outcome. Write $w_{ij}=2 q_i q_j/Z$ for the unordered pair mass, $w_{ii}=0$, and $\pi_i=\sum_j w_{ij}$. At the root $t=1$.

Choose the saturated set $H=\{i:x_i\ge\pi_i\}$ and its complement $L$ on the support. If the pair meets $H$, select a member of $H$, splitting equally if both are members. Each $i$ in $H$ receives $y_i=\pi_i-\tfrac12\sum_{j\in H}w_{ij}$, at most its demand.

For the remaining pairs define

$$
D_i=\frac{2q_i}{Z}\left(\sum_{j\in L}q_j-q_i\right),
\qquad a_i=\frac{x_i}{D_i}\quad(i\in L).
$$

Use zero for $0/0$ and fall back if $D_i=0<x_i$. Take the two largest ratios with multiplicity, padding with zeros if needed. If their sum is at most one, every low-low pair can assign $a_i$ and $a_j$ to its members. Fill the unused probability from the normalized remaining demand on $H$, outside the support and on the virtual outcome. If the test fails, use sparse rank exchange. The implementations fall back conservatively near equality.

**Why this works.** Each low token gets exactly $D_i a_i=x_i$. Let $E$ denote a pair meeting $H$. A verifier can hit on at most $\Pr(E)$ mass there, and on at most $\sum_{i\in L}x_i$ elsewhere. The split achieves both terms. Outside $E$ the correction has support disjoint from the pair. The resulting law is the expanded target and the one-step hit probability is optimal. Taking $H$ empty gives the cheaper ratio test. Both tests use the full distributions at the prefix, independently of the identity of the observed pair. Switching on one observed pair alone can bias the result.

**Tree placement.** With upper levels fixed, a hit at the last layer adds exactly one draft token. Both rules have the same conditional expected contribution there. Averaging over upper-level histories preserves expected tokens per cycle. Switching earlier can redistribute reach between subtrees. The output law still holds, but the same yield argument no longer applies.

| Policy | At positive reach | At zero reach |
|---|---|---|
| `prune` | Sparse exchange | Skip |
| `last` | Full test only at the parent of leaves | Skip |
| `ratio` | Empty-set test at every layer | Skip |
| `route` | Full test at every layer | Skip |

```python
from dual_draft import build_routed_plan

plan = build_routed_plan([1, 1, 1], [8, 1, 1], policy="last", terminal=True)
print(plan.path)                # saturated
print(plan.conditional(1, 2))   # approximately (0.4, 0.3, 0.3, 0.0)
```

For this example A is saturated. Pairs AB and AC always return A. On BC the two candidates each receive 0.3 and the rest returns to A. Averaging over all three pairs yields (0.8, 0.1, 0.1). The last entry returned by the API is the virtual outcome. Call `propose` with the same weights and map local indices back to the common vocabulary.

The direct path takes linear work in the input size. On failure the fallback still sorts. Zero-reach pruning and backend fusion are implementation choices. [Prior work](related-work.md) describes the foundations used here.
