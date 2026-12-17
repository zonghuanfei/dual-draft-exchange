# A direct verifier for two distinct proposals

**Huanfei Zong · 17 December 2026**

[Reference code](../dual_draft/exchange.py) · [CUDA implementation](../benchmarks/paths.cu) · [Prior work](related-work.md)

## What is being optimized?

At one prefix, let $p$ denote the normalized target distribution. Fix positive draft weights $q$ summing to one on a support of $n\ge2$ tokens. Extra target tokens can lie outside that support. Both candidates must be chosen before seeing the target scores. Draw an ordered pair with

$$
P(i,j)=\frac{q_i q_j}{Z},\quad i\ne j,\qquad Z=1-\sum_i q_i^2.
$$

One implementation draws the first token with mass $q_i(1-q_i)/Z$ and draws the second from the remaining weights. Drawing the first directly from $q$ would give successive sampling, a different law. The odds transform applied to the draft model in the main benchmark is optional. It changes the proposal weights, so the verifier must use the same transformed weights.

We want to generate a token with marginal $p$ while maximizing the probability that it is one of the pair. For any set $A$ of draft tokens, the probability of both tokens being inside $A$ is $[q(A)^2-\sum_{i\in A}q_i^2]/Z$. The excess of that value over $p(A)$ is a lower bound on the miss probability. The optimal value and related prefix reductions have prior literature, notably [Hu et al.](https://arxiv.org/pdf/2502.18779v2#page=5).

## Return the diagonal to an auxiliary problem

Imagine two independent draws. If both are token $i$, any rule selecting a real candidate must return $i$. The auxiliary target can therefore assign precisely this extra probability to that token.

$$
p'_i=Zp_i+q_i^2.
$$

If an auxiliary selector has winner marginal $w$, conditioning the input pair on being distinct gives winner marginal $v_i=(w_i-q_i^2)/Z$. This identity applies before final acceptance. Using $p'_i/w_i$ as the acceptance ratio on distinct pairs would generally be wrong.

## Build a sparse random ranking

Sort by increasing $p'_i/q_i$, breaking ties by index. Use the resulting order for the rest of the construction. Let

$$
Q_i=\sum_{k\le i}q_k,\quad b_i=Q_i^2-Q_{i-1}^2,\quad h_i=Q_i+Q_{i-1},\quad d_i=b_i-p'_i .
$$

The larger of two independent ranks wins with mass $b_i=q_i h_i$. In order, enqueue negative gaps. Use each positive gap to fill earlier waiting deficits, oldest first. Write $f_{ij}$ for the amount sent from $j$ to $i<j$ and $r_i$ for the gap left after matching. For each nonzero flow use

$$
M_{ij}=M_{ji}=\frac{f_{ij}}{h_j-h_i},\qquad M_{ii}=q_i-\sum_{j\ne i}M_{ij}.
$$

Every matched pair satisfies $h_i<p'_i/q_i\le p'_j/q_j<h_j$. For each receiver, the total incoming flow is at most $p'_i-b_i$ and the denominator is at least $p'_i/q_i-h_i$. The off-diagonal row mass is thus at most $q_i$. The corresponding donor argument uses $b_j-p'_j$ and $h_j-p'_j/q_j$. Consequently the diagonal is nonnegative. Every match exhausts a donor or receiver. At most $n-1$ undirected edges are needed.

Token $i$ independently draws a temporary rank from $M_{i,:}/q_i$. Choose the original identity with the higher rank and break ties for the first draw. Symmetry keeps the unconditional rank marginal equal to $q$. Counting both positions, the multiplier for rank $k$ is $Q_k+Q_{k-1}$, including ties exactly once. Hence $w=Mh=p'+r$. The implementation integrates out both rank draws with a cumulative sum. This preserves the original candidate IDs in the tree.

## Correct the winner

On distinct inputs $v_i=p_i+r_i/Z$. Accept a winner with $v_i>0$ with probability $\min(1,p_i/v_i)$. On rejection sample from normalized $(p-v)_+$ including target mass outside the draft support. The output mass at $i$ is $\min(p_i,v_i)+(p_i-v_i)_+=p_i$.

During the scan, a surplus becomes stranded exactly when the running sum sets a new positive record. Thus

$$
\sum_i(r_i)_+=\max\left(0,\max_k \left[Q_k^2-\sum_{i\le k}p'_i\right]\right).
$$

After division by $Z$ this is the rejection probability and a prefix lower bound on misses. A miss requires rejection, so the rule attains the bound. The statement is about this sampling law and one step. It gives no universal ordering of proposal laws or runtime.

## Conditional tree use

Following [UniVer](https://arxiv.org/html/2605.04543v2#S4), use the scaled target $t p$ with a virtual outside outcome of mass $1-t$ at node reach $t$. Let $a,b$ be the conditional probabilities allocated to the two children, including any accidental fallback hits. Process the left subtree with reach $a$ and the right subtree conditional on left failure with reach $b/(1-a)$. If $a=1$, the right branch is unreachable. The fallback is normalized on the other outcomes. Use fresh randomness below each node. Ranking never changes the cached tokens.

The positional extension relies on the existing prefix mechanism. Optimality of the whole tree does not follow from optimizing one node. The sequential construction needs sorting plus a linear scan and sparse storage. The released GPU kernel specializes to 32 support entries and uses parallel scans and interval matching.

## Why a universally superior proposal is impossible here

Suppose the competitor always includes its top token and draws one more from the tail. To dominate it on every possible target, another two-distinct-token law would have to include each token at least as often. Test this with a target concentrated on each individual token. The inclusion probabilities sum to two for each law, so all must be equal. The head must then always appear and the remaining inclusion probabilities determine the whole unordered pair law. If the competitor already attains its law's optimum, no strict universal improvement is possible.

This explains why the matched ablation and the comparison with UniVer answer different questions. The former tests a selection mechanism. The latter also changes the candidate distribution.

## Optional bound on the cost of omitting the top token

Here is a useful special case, separate from the all-token odds weighting used in the main run. Give the head token a positive weight $a$ and let the remaining weights be a distribution $r$ summing to one. Set $b=1-\sum_i r_i^2$. Under the product-weight distinct-pair law, the probability of omitting the head is $\delta=b/(2a+b)$.

Conditioned on seeing the head, the other token has distribution $r$. Let $H_S$ be the optimal hit rate of that fixed-head strategy and $H_T$ the optimal hit rate of the tail-only pairs. Optimizing the entire law can always emulate the strategy that solves the two cases separately. Thus $H\ge(1-\delta)H_S+\delta H_T\ge H_S-\delta$. A target concentrated entirely on the head attains equality in the last bound. If the tail contains only one token, simply keep the fixed pair.

For $0<\varepsilon<1$, choosing $a\ge b(1-\varepsilon)/(2\varepsilon)$ caps the worst-case loss at $\varepsilon$. This is a statement about one-step hit probability. Larger caps can yield larger average improvements, with larger individual losses. [Exploratory calculations](../results/regret.json) use this one-parameter modification. The cap was not applied in the end-to-end timing experiments.
