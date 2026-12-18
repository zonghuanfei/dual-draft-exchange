"""A deterministic conditional verifier for k DISTINCT product-weight proposals.
NumPy reference in float64. The sampling law is conditional Poisson (CPS).
Weights q>0 need not sum to one. Target can contain extra entries outside the draft
support. Its final entry may, for example, represent a virtual parent rejection.
"""

import operator
import numpy as np


def _vector(values, *, positive=False):
    a = np.asarray(values, dtype=np.float64)
    if (
        a.ndim != 1
        or not a.size
        or not np.isfinite(a).all()
        or a.min() < 0
        or (positive and a.min() == 0)
    ):
        raise ValueError("expected a finite nonnegative vector with nonempty support")
    total = a.sum()
    if not 0 < total < np.inf:
        raise ValueError("invalid weight sum")
    norm = a / total
    if positive and (norm <= 0).any():
        raise ArithmeticError("normalized weights underflowed")
    return norm


def _quota(k, n):
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("expected an integer quota")
    try:
        k = operator.index(k)
    except TypeError as exc:
        raise ValueError("expected an integer quota") from exc
    if not 1 <= k <= n:
        raise ValueError("quota must be between 1 and the size of the support")
    return k


def weights(q, k):
    """b[i] = P(max S=i). Elementary symmetric recurrence in increasing rank."""
    e = np.zeros(k + 1)
    e[0] = 1
    b = np.zeros(len(q))
    for i, x in enumerate(q):
        b[i] = x * e[k - 1]
        e[1:] += x * e[:-1]
    if not (e[k] > 0 and np.isfinite(e[k])):
        raise ArithmeticError("unrepresentable normalizer")
    return b / e[k]


def project(q, b, p):
    """Least concave majorant of (sum(q), sum(b-p))."""
    blocks = []
    for i in range(len(q)):
        a = i
        mass = q[i]
        gap = b[i] - p[i]
        while blocks and blocks[-1][2] * mass <= gap * blocks[-1][1]:
            a, w, d = blocks.pop()
            mass += w
            gap += d
        blocks.append((a, mass, gap))
    v = np.zeros_like(p)
    s = np.zeros_like(p)
    slack = np.zeros(len(p) - 1)
    for j, (a, mass, gap) in enumerate(blocks):
        z = blocks[j + 1][0] if j + 1 < len(blocks) else len(p)
        if z == a + 1:
            v[a] = b[a]
            s[a] = b[a] / q[a]
        else:
            s[a:z] = p[a:z] / q[a:z] + gap / mass
            v[a:z] = s[a:z] * q[a:z]
            # The two block endpoints are tight exactly, even near machine precision.
            slack[a : z - 1] = np.cumsum(v[a : z - 1] - b[a : z - 1])
    if min(v.min(), slack.min(initial=0)) < -5e-12:
        raise ArithmeticError("infeasible projection")
    return np.maximum(0, v), np.maximum(0, slack), np.maximum(0, np.diff(s))


def message(q, d, g):
    # Ratio = c/(c+left), c=d/g. At a tight cut d=0 choose a cut, even for g=0.
    out = np.zeros_like(d)
    inside = q.copy()
    for i in range(len(d)):
        if d[i] > 0:
            out[i] = d[i] / (d[i] + inside[i] * g[i])
            inside[i + 1] += out[i] * inside[i]
    return out, inside


class PathPlan:
    """Conditional verification plan for a fixed distribution and quota.

    The first len(weights_in) target entries align with local draft IDs.
    Append any outside mass explicitly. Pass the same weights to draw_cps.
    Plan.optimal gives the one-step hit rate averaged over proposal sets.
    """

    def __init__(self, weights_in, target, k):
        q = _vector(weights_in, positive=True)
        p = _vector(target)
        self.n = n = len(q)
        self.k = k = _quota(k, n)
        if len(p) < n:
            raise ValueError("target must include every draft token")
        self.target = p
        with np.errstate(over="raise", invalid="raise"):
            ratios = p[:n] / q
        self.order = np.argsort(ratios, kind="stable")
        self.rank = np.empty(n, int)
        self.rank[self.order] = np.arange(n)
        self.q = q = q[self.order]
        self.p = x = p[self.order]
        self.b = b = weights(q, k)
        self.v, self.d, self.g = project(q, b, x)
        self.left, self.L = message(q, self.d, self.g)
        self.right, self.R = message(q[::-1], self.d[::-1], self.g[::-1])
        self.R = self.R[::-1]
        self.right = self.right[::-1]
        self.keep = np.minimum(1.0, np.divide(x, self.v, out=np.zeros(n), where=self.v > 0))
        c = p.copy()
        c[self.order] = np.maximum(0, x - self.v)
        self.miss = float(c.sum())
        self.residual = c / self.miss if self.miss > 0 else p.copy()
        self.optimal = 1.0 - max(0.0, float(np.cumsum(b - x).max()))
        if abs(self.optimal + self.miss - 1) > 1e-10:
            raise ArithmeticError("projection vs cut")

    def _ids(self, observed):
        ids = np.asarray(observed)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(ids) != self.k
            or len(set(ids)) != self.k
            or ids.min() < 0
            or ids.max() >= self.n
        ):
            raise ValueError("expected k distinct integer proposal IDs in range")
        return ids.astype(np.intp, copy=False)

    def winner(self, S):
        """Return the pre-correction winner law in the observed order."""
        ids = self._ids(S)
        z = self.rank[ids]
        j = max(z)
        q = self.q[: j + 1]
        obs = np.zeros(j + 1, bool)
        obs[z] = True
        tail = self.R[j] - q[j]
        a = np.empty(j + 1)
        a[j] = 1.0 / (self.L[j] + tail)
        a[:j] = a[j] * np.cumprod(self.left[:j][::-1])[::-1]
        jump = np.diff(a, prepend=0.0)
        count = np.cumsum(obs[::-1])[::-1]
        unseen = np.cumsum(np.where(obs, 0.0, q)[::-1])[::-1]
        win = (a * q + np.cumsum(jump * (unseen + tail) / count))[z]
        if not np.isfinite(win).all() or min(win) < -1e-12 or abs(win.sum() - 1) > 1e-10:
            raise ArithmeticError("bad conditional weights")
        win = np.maximum(win, 0.0)
        return win / win.sum()

    def branches(self, S):
        """Return accepted mass per observed ID and the correction probability."""
        ids = self._ids(S)
        acc = self.winner(ids) * self.keep[self.rank[ids]]
        return acc, max(0.0, 1.0 - acc.sum())

    def conditional(self, S):
        """Output law given this set. Its CPS average is the target."""
        acc, rest = self.branches(S)
        y = rest * self.residual
        y[np.array(S, dtype=int)] += acc
        return y


def draw_cps(weights_in, k, rng):
    """Exact backwards subset draw in real arithmetic, followed by uniform random order."""
    q = _vector(weights_in, positive=True)
    n = len(q)
    k = _quota(k, n)
    E = np.zeros((n + 1, k + 1))
    E[:, 0] = 1.0
    for i, x in enumerate(q):
        E[i + 1, 1:] = E[i, 1:] + x * E[i, :-1]
    if not E[n, k] > 0:
        raise ArithmeticError("CPS normalizer underflowed")
    items = []
    for i in range(n - 1, -1, -1):
        if rng.random() * E[i + 1, k] < q[i] * E[i, k - 1] or k == i + 1:
            items.append(i)
            k -= 1
            if not k:
                break
    rng.shuffle(items)
    return items


def proposal(draft, k):
    """Transform the raw draft once. A singleton retains the raw law."""
    d = _vector(draft, positive=True)
    k = _quota(k, len(d))
    if k == 1:
        return d
    largest = int(d.argmax())
    c = 1.0 - d
    c[largest] = np.delete(d, largest).sum()
    w = d / np.maximum(c, 1.0e-150)
    w /= w.sum()
    return w if w.max() <= 0.999999 else (1.0 - 1.0e-6) * w + 1.0e-6 / len(w)
