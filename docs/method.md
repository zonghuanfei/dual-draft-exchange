# From a distinct draft set to conditional branch probabilities

[Reference verifier](../dual_draft/path.py) · [Exact checks](../checks/fractions_check.py) · [Experiments](experiments.md)

A draft model proposes a set of distinct tokens. The target model supplies probabilities at that prefix. A verifier must decide how much probability to give each observed token and when to draw a correction. A scalar acceptance bound alone leaves this allocation unspecified.

## 1. The law and a necessary cut

Normalize the positive weights $q_1,\ldots,q_n$ to sum to one. A size-$k$ conditional Poisson sample (CPS) has law

$$
\Pr(S)=\frac{\prod_{i\in S}q_i}{e_k(q)},\qquad 1\le k\le n,
$$

where $e_k$ is the elementary symmetric polynomial of degree $k$ and $e_0=1$. The algorithm also accepts a target with mass outside this support. For a node reached with probability $t$, use $p=tP$ and append a virtual rejection atom of mass $1-t$. The first $n$ entries align with the draft weights. All guarantees below concern the supplied target law averaged over draft sets and verification randomness at a fixed prefix.

Sort by increasing $p_i/q_i$ with stable ties. With zero initial prefix sums define

$$
Q_i=\sum_{h\le i}q_h,\qquad
b_i=\frac{q_i e_{k-1}(q_{1:i-1})}{e_k(q)},\qquad
D_i=\sum_{h\le i}(b_h-p_h).
$$

Here $b_i=\Pr(\max S=i)$. If the whole set lies in a prefix, a hit must spend output mass in that prefix. Thus a miss has probability at least $\max_{0\le i\le n}D_i$. The optimal value and prefix reduction are known from [Hu et al.](https://arxiv.org/pdf/2502.18779v2#page=5). The construction below attains this bound while returning all branch masses for one observed set.

## 2. Build a winner marginal

Let $G$ be the least concave majorant of the points $(Q_i,D_i)$ including the origin. Pool consecutive segments until their slopes are nonincreasing. Write

$$
c_i=\frac{G(Q_i)-G(Q_{i-1})}{q_i},\qquad
v_i=p_i+q_i c_i,\qquad s_i=v_i/q_i,\qquad
\delta_i=G(Q_i)-D_i=\sum_{h\le i}(v_h-b_h).
$$

The endpoint slacks vanish, so $v$ sums to one. Within each segment $s_i$ is nondecreasing. At a contact $i$, the adjacent slacks give $v_i\le b_i$ and $v_{i+1}\ge b_{i+1}$. Since $b_i/q_i$ is nondecreasing, the ordering extends across contacts. Also $v_1\ge b_1\ge0$. By decreasing slopes,

$$
\sum_i(v_i-p_i)_+ = \max G = \max_i D_i.
$$

The remaining problem is to realize $v$ using winners drawn only from $S$.

## 3. Turn the slack into a path

Let $g_i=s_{i+1}-s_i$. Between adjacent ranks put conductance $w_i=\delta_i/g_i$. A zero slack cuts the edge, including when the gap also vanishes. A positive slack at zero gap contracts the edge. Write $L_w$ for the weighted path Laplacian. With no contractions put

$$
A=(\operatorname{diag}(q)+L_w)^{-1}.
$$

The flux identity $(L_ws)_i=\delta_{i-1}-\delta_i=b_i-v_i$ yields $Ab=s$. Constant signals give $Aq=\mathbf 1$. For contractions, sum both right-hand sides over each merged block and lift the inverse by repeating its block rows and columns. Internal fluxes cancel, preserving both identities.

To avoid a dense inverse, eliminate from the left with

$$
L_1=q_1,\qquad
\beta_i=\frac{\delta_i}{\delta_i+g_iL_i},\qquad
L_{i+1}=q_{i+1}+\beta_iL_i .
$$

Use zero for a cut and one for a contraction. Mirror the recursion from the right to obtain $R_i$ and the reverse coefficients. Tridiagonal elimination gives $A_{jj}=1/(L_j+R_j-q_j)$ and $A_{ij}=\beta_i A_{i+1,j}$ for $i<j$, with the reflected recursion on the right.

## 4. Why the allocation works

For interval $I=[l,r]$ define a nonnegative weight, with out-of-range entries set to zero,

$$
B_I=A_{lr}-A_{l-1,r}-A_{l,r+1}+A_{l-1,r+1}.
$$

Indeed, by symmetry and the two recursions this equals $A_{lr}$ times one minus the left boundary coefficient and one minus the right boundary coefficient, multiplied together. Both coefficients lie in $[0,1]$. Telescoping twice gives $\sum_{I\ni i,j}B_I=A_{ij}$. Hence $\sum_{I\ni j} B_I q(I)=1$ by $Aq=\mathbf 1$, with $q(I)=\sum_{i\in I}q_i$.

For the proof, imagine drawing an interval containing $j=\max S$ with probability $B_I q(I)$. Set $T=S\cap I$ and $r'=|T|$. A proposed winner $i\in T$ receives probability

$$
\frac{q_i+[q(I)-q(T)]/r'}{q(I)}.
$$

Each selected token keeps its own weight and receives an equal share of unselected weight inside the interval. Conditional on this interval, the outside set and $r'\ge1$, the inside set still has the CPS law. The interval probability is constant over all compatible inside sets. Swapping one identity gives

$$
q_h\Pr(i\in T,h\notin T)=q_i\Pr(h\in T,i\notin T).
$$

Summing over $h\in I$ shows that the expected share of unused weight for $i$ is $q_i\Pr(i\notin T)$. Adding its retained weight gives conditional winner probability $q_i/q(I)$. The marginal is therefore $q_i\sum_{I\ni i}B_I\sum_{j\in I} b_j=q_i(Ab)_i=v_i$.

## 5. Eliminate the interval draw

For the observed set, compute only $a_i=A_{ij}$ for $i\le j$, with $a_0=0$. Let $U_l$ be the sum of weights of unselected ranks in $[l,j]$ and $N_l=|S\cap[l,j]|$. The conditional winner mass for $i\in S$ is

$$
W_i(S)=q_i a_i+\sum_{l=1}^i (a_l-a_{l-1})\frac{U_l+R_j-q_j}{N_l}.
$$

For a fixed $l$, summing $B_{[l,r]}$ over $r\ge j$ gives $a_l-a_{l-1}$. For an unselected $h>j$, the same sum over $r\ge h$ equals $(a_l-a_{l-1})A_{jh}/A_{jj}$. Summing these contributions against $q_h$ adds $R_j-q_j$ by the right recursion. One reverse scan and one forward scan suffice.

Allocate branch mass $x_i=W_i(S)\min(1,p_i/v_i)$, using zero at $v_i=0$. Give the remaining probability to a draw from normalized $(p-v)_+$, with $v=0$ off support. Skip the correction when the remainder is zero. Averaging over $S$ gives $\min(p,v)+(p-v)_+=p$. The expected rejection rate equals the cut bound. Every miss requires a rejection, so the hit rate is optimal.

**Cost.** The elementary symmetric recurrence and sorting take $O(nk+n\log n)$ time. A prepared query takes $O(n+k)$ time. The verifier uses $O(n+k)$ space, plus any outside correction entries. The separate reference sampler stores an $O(nk)$ prefix table. The model benchmark fixes $n=32$ and $k\le3$. The mathematical identities use real arithmetic.

## 6. Propagating conditional means

Fix the assigned parent masses $x_i$, child laws, target distributions $P_i$ and quotas. At the time of choosing the order, no sampled grandchild identities may be used. If a set $J$ of siblings precedes child $i$, the remaining mass is $m_J=1-\sum_{j\in J}x_j$. The probability of reaching the branch is $m_J$. The success probability passed to its child is $x_i/m_J$. At zero remainder all later contributions vanish.

Let $C_i(H)$ be the probability that the child draft set lies inside $H$. The best contribution to the next depth is

$$
V_i(m,x_i)=\min_H\{m[1-C_i(H)]+x_iP_i(H)\}.
$$

A leaf contributes zero. For one draft, $V_i(m,x_i)=\sum_h\min(mq_{ih},x_iP_{ih})$. For CPS, the prefix order is unchanged by scaling the target, so a child can store the affine lines once.

**Conditioning.** Each minimum of affine functions is jointly concave in $(m,x_i)$. For a fixed order, $m$ is affine in the earlier masses. Averaging out the auxiliary interval draws therefore preserves current expected hits and weakly increases attainable expected next-depth hits by Jensen's inequality. This uses fresh independent child draws and one-step optimal child verification. It gives no bound on later depths or elapsed time.


### Equality and strict improvement

In a finite vocabulary, choose a minimizing set $H$ in Eq. (11) at the mean input to a child. Evaluated at each random input, the affine objective for that same set bounds the child optimum from above. The expected difference equals the Jensen gap. It is zero exactly when a common minimizing set works for every draw of positive probability. The test applies separately to each child.

For a single proposal this reduces to a sign check on $m_i q_h-x_i P_i(h)$ for each token $h$. A strictly positive gain requires and is implied by both signs occurring for some token. Ties alone do not suffice. See Appendix A.5 and the [exact test](../checks/common_minimizer.py).

### Three-token example

Use equal draft weights, target probabilities $(1,2,3)/6$ and $k=2$. In the order $(1,2)$, $(1,3)$, $(2,3)$ the two probabilities are respectively $(5,11)/16$, $(3,13)/16$, $(5,11)/16$. Averaging the three rows restores the target.

For the observed pair $(1,3)$, visit branch 1 before branch 3 and let $a$ be the first branch mass. Its child proposes one token with distribution $(1/4,3/4)$, against target $(1,0)$. The other child always succeeds. The next-depth hit probability is $\min(a,1/4)+1-a$. Drawing an interval sets $a=1/2$ with probability $3/8$ and zero otherwise, giving $29/32$ in expectation. Integration passes $a=3/16$ and gives one. The [executable example](../examples/three_tokens.py) uses zero-based token IDs.


Changing the order changes which capacity binds. If branch 3 is visited first, the remaining mass at branch 1 is $m_1=a$. Its contribution is then $a/4$, and both interval policies give $55/64$. The [rational check](../checks/strict_gain.py) evaluates both orders directly from the set objective.
