# Stationary ranks, exact baselines and the last level

This note extends [the original construction](method.md). The draft support size $n$ counts possible tokens. The verifier receives exactly two distinct candidates. Let $Z=1-\sum_i q_i^2$ and let $x_i$ denote the target demand on the support. Other demand can be aggregated in an outside outcome. Sort by $s_i=q_i+Zx_i/q_i$, breaking ties by token index. Define

$$Q_k=\sum_{i\le k}q_i,\quad h_i=Q_{i-1}+Q_i,\quad d_i=q_i(h_i-s_i),\quad D_k=\sum_{i\le k}d_i,\quad L_k=\max_{0\le j\le k}D_j.$$

The optimal hit rate is $1-L_n/Z$. The optimum for conditional Poisson sampling has prior work, in particular [Hu et al., Section 4.2](https://arxiv.org/pdf/2502.18779v2#page=6). The question here is how to realize the two conditional branches.

## How many off-diagonal entries are needed?

Assume both candidates draw ranks independently given their identities from a common stochastic matrix $K$, with $q^\top K=q^\top$. Higher rank wins, ties go to the earlier candidate. Acceptance depends only on winner identity. After rejection the correction is independent of the pair and uses the normalized deficits. Allow any correspondence of tokens to ranks. The worst-case minimum support for an optimal rule in this class is $2n-2$ directed off-diagonal entries, or $n-1$ unordered edges, for $n\ge3$.

The symmetric construction gives both upper bounds. For the lower bound take $q_i=1/n$, $g=1/[n(n-1)]$ and an on-support target with $|p_i-1/n|<1/(2n^2)$ for every $i$. All proper nonempty set constraints are strict. For a set of size $m$, the uniform slack $m(n-m)g$ exceeds its largest possible perturbation. Thus optimal hit rate is one.

Suppose the winner law $v$ differs from $p$. Choose $v_i>p_i$ and $v_j<p_j$. Any win by $i$ without $j$ risks a miss upon correction to $j$. Hence $i$ can win only against $j$ and $v_i\le2g$. For $n\ge4$ this contradicts $p_i>2g$. For $n=3$ write $k$ for the other token. Since $i$ never beats $k$ in either order, independence implies every possible rank for $k$ strictly exceeds every possible rank for $i$. Then $k$ beats $j$ at least as often as $i$ does. We get $v_k\ge1/3+v_i>p_k$. A win by $k$ against $i$ again risks a miss upon correction to $j$. Thus $v=p$.

For a fixed support of $e$ directed off-diagonal entries, eliminating the diagonal leaves balanced flows because $K$ is doubly stochastic. On a connected underlying graph the balance equations have rank $n-1$. The affine image

$$v_i=g\left[\sum_{\ell=1}^n (2\ell-1)K_{i\ell}-1\right]$$

has dimension at most $e-n+1$. When $e<2n-2$, this is less than the dimension of the target simplex. On a disconnected graph each component has a fixed total winner mass by the column sums. Again the image lies in a proper affine subspace. There are finitely many supports and permutations, so their union misses almost every target in the open region above. An unordered edge accounts for at most two directed entries. This establishes both bounds. Correlated ranks, nonstationary kernels and pair-dependent correction are outside the claim.

## Distinguishing a direct scan from projection and matching

Our comparison combines the one-dimensional [convex-order projection](https://arxiv.org/pdf/1709.05287#page=7) with the [inverse-transform martingale coupling](https://arxiv.org/pdf/1808.01390#page=19). We implement the combination locally. Let $G$ be the least concave majorant of $(Q_k,D_k)$ including both endpoints. Add the segment slopes of $G$ to the scores $s$. Scores stay ordered inside each constant-slope block. At a slope change the corrected left score is at most $h_k$ and the next corrected score at least $h_{k+1}$. Corrected cumulative excess is $D_k-G(Q_k)\le0$ and ends at zero. Matching these corrected demands gives positive residual mass $\max G=L_n$, the same optimum as direct matching.

When $D_n=0$ and every prefix excess is nonpositive, projection does nothing. With consistent interval labels the two constructions can coincide. In general they can differ. For uniform weights on six tokens and $p=(0,850,3253,3280,3430,4187)/15000$, both hit with probability 0.99. Direct matching uses three edges, projection followed by matching uses four. Direct effective scores at positions three and four are 1.251 and 1.210, in reverse order.

## Why FIFO?

Let $M=\mathrm{diag}(q)K$, $r_i=(Mh)_i-q_i s_i$, $A_k=\sum_{i\le k}(r_i)_+$. Putting the first $Q_k$ mass in the lowest available ranks minimizes their weighted sum, hence $A_k\ge L_k$. FIFO attains equality at every prefix.

Restrict to symmetric exchanges and fix the ordered labels. A transfer $f_{ij}$ from $j$ to $i<j$ costs $f_{ij}C(i,j)/Z$ in probability of assigning a different rank to a uniformly selected candidate, with

$$C(i,j)=\frac{2-q_i-q_j}{h_j-h_i}\ge1.$$

Moving either endpoint away from the other reduces the cost. For $i<i'<j$, the difference $C(i',j)-C(i,j)$ equals $[q_i-q_{i'}+(h_{i'}-h_i)C(i,j)]/(h_j-h_{i'})$. It is nonnegative and decreases as $j$ increases. This is the Monge inequality for ordered matching. See [Adler et al.](https://adler.ieor.berkeley.edu/ilans_pubs/monge_1993.pdf) for background.

Eliminate transshipment by shortcutting equal flows. This preserves net changes and cannot increase cost or row usage. Trim excess transfers that turn donors into deficits or receivers into surpluses. Total positive residual cannot increase and cannot drop below $L_n$. With $A_k=L_k$ for all $k$, a receiver cannot have a positive residual. Donor quantities are then fixed at $(d_i)_+-(L_i-L_{i-1})$. Filling the earliest deficits and matching in order attains the minimum, giving FIFO. With only $A_n=L_n$ imposed, take $\sum_i(d_i)_+-L_n$ mass from the latest donors and earliest deficits, then match in order. This moves endpoints farther apart, keeps $i<j$, and retains row feasibility by $h_i<s_i\le s_j<h_j$. This second construction minimizes rank changes under the weaker requirement. It can use more edges. The GPU evaluates branch probabilities directly, so rank changes do not measure runtime.

## Evidence and scope

The [v3 reproduction guide](../benchmarks/v3/README.md) covers the independent flow and LP comparison, integer support-rank checks, real and synthetic instances, and matched timing. The [terminal-only certificate](certificate.md) preserves expected yield when earlier levels are held fixed. Its mean local verification savings and full decode throughput are reported separately. None of the local objectives implies optimal whole-tree yield or wall time.