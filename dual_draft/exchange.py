"""Reference implementation of sparse rank exchange for two distinct draft tokens.

Tokens 0..n-1 are the draft support. Extra target entries are outside this support.
Indices of candidates refer to their original identities, never their temporary ranks.
All computations use Python double precision. This module has no ML dependencies.
"""

from collections import deque
from dataclasses import dataclass
from math import fsum, isfinite
from random import Random
from typing import Sequence


def _normalize(x: Sequence[float], *, positive: bool = False) -> tuple[float, ...]:
    values = tuple(float(v) for v in x)
    if not values or any(not isfinite(v) or v < 0 or (positive and v == 0) for v in values):
        raise ValueError(
            "expected finite non-negative weights, strictly positive on draft support"
        )
    total = fsum(values)
    if total <= 0:
        raise ValueError("zero total weight")
    return tuple(v / total for v in values)


def odds_weights(draft: Sequence[float], *, preserve_tail: bool = False) -> tuple[float, ...]:
    """Optional proposal transform used in the benchmark. Supply the result to BOTH steps."""
    q = _normalize(draft, positive=True)
    if len(q) < 2:
        raise ValueError("need at least two distinct draft tokens")
    head = max(range(len(q)), key=q.__getitem__)
    tail = fsum(v for i, v in enumerate(q) if i != head)
    w = _normalize([v / (tail if i == head else 1 - v) for i, v in enumerate(q)])
    eps = 1e-6
    if w[head] <= 1 - eps:
        return w
    if preserve_tail:
        rest = fsum(v for i, v in enumerate(w) if i != head)
        return tuple(1 - eps if i == head else eps * v / rest for i, v in enumerate(w))
    return tuple((1 - eps) * v + eps / len(q) for v in w)


def _draw(w: Sequence[float], rng: Random) -> int:
    z = rng.random() * fsum(w)
    last = -1
    for i, value in enumerate(w):
        if value > 0:
            last = i
            if z < value:
                return i
            z -= value
    if last < 0:
        raise ValueError("empty support")
    return last


def propose(weights: Sequence[float], rng: Random) -> tuple[int, int]:
    """Draw an ordered pair with mass q[i]*q[j]/Z for i != j, before target evaluation."""
    q = _normalize(weights, positive=True)
    if len(q) < 2:
        raise ValueError("need at least two distinct draft tokens")
    head = max(range(len(q)), key=q.__getitem__)
    tail = fsum(v for i, v in enumerate(q) if i != head)
    first = _draw([v * (tail if i == head else 1 - v) for i, v in enumerate(q)], rng)
    second = _draw([v if j != first else 0 for j, v in enumerate(q)], rng)
    return first, second


@dataclass(frozen=True)
class Plan:
    """One prefix. Last residual slot represents a virtual rejection of the parent."""

    q: tuple[float, ...]
    target: tuple[float, ...]
    Z: float
    ranks: tuple[tuple[tuple[int, float], ...], ...]
    keep: tuple[float, ...]
    residual: tuple[float, ...]
    edges: tuple[tuple[int, int, float], ...]
    optimum: float
    reach: float

    def _split(self, a: int, b: int) -> tuple[float, float]:
        if not (0 <= a < len(self.q) and 0 <= b < len(self.q) and a != b):
            raise ValueError("expected two different tokens on draft support")
        # Each sparse row is sorted. Integrate the two random ranks, breaking ties for a.
        j, cumulative, wins = 0, 0.0, 0.0
        row = self.ranks[b]
        for rank, mass in self.ranks[a]:
            while j < len(row) and row[j][0] <= rank:
                cumulative += row[j][1]
                j += 1
            wins += mass * cumulative
        wins = min(1.0, max(0.0, wins))
        return wins * self.keep[a], (1.0 - wins) * self.keep[b]

    def conditional(self, a: int, b: int) -> tuple[float, ...]:
        """Output probabilities given the pair. Last entry is virtual, zero at reach=1.

        Mass landing on either candidate via the fallback is included in its probability.
        """
        left, right = self._split(a, b)
        rem = max(0.0, 1.0 - left - right)
        row = [rem * v for v in self.residual]
        row[a] += left
        row[b] += right
        return tuple(row)

    def sample(self, a: int, b: int, rng: Random) -> int | None:
        """Return a token ID or None for the virtual outcome when reach < 1."""
        out = _draw(self.conditional(a, b), rng)
        return None if out == len(self.target) else out


def build_plan(
    weights: Sequence[float],
    target: Sequence[float],
    *,
    reach: float = 1.0,
    exchange: bool = True
) -> Plan:
    """Sort and match deficits in FIFO order. O(n log n + len(target)) time.

    The same positive weights must be used by propose(). No hidden transform is applied.
    The verifier preserves the normalized target, augmented with (1-reach) at a virtual
    outcome. Setting exchange=False gives the matched, recalibrated ablation.
    """
    q = _normalize(weights, positive=True)
    p = _normalize(target)
    n = len(q)
    if n < 2 or len(p) < n or not 0 <= reach <= 1:
        raise ValueError("check support sizes and reach in [0, 1]")
    head = max(range(n), key=q.__getitem__)
    Z = fsum(v * (1 - v) for i, v in enumerate(q) if i != head)
    Z += q[head] * fsum(v for i, v in enumerate(q) if i != head)
    if Z < 1e-14:
        raise ValueError("ill-conditioned weights: use a less concentrated proposal")
    goal = tuple(reach * v for v in p)
    order = sorted(range(n), key=lambda i: Z * goal[i] / q[i] + q[i])
    rank_of = {i: k for k, i in enumerate(order)}
    rows = [[] for _ in q]
    edges, queue = [], deque()
    gaps, rates = [0.0] * n, [0.0] * n
    # Positive binary floats share a power-of-two denominator. Store prefix weights
    # as integers to evaluate small differences of nearly equal rank rates stably.
    fractions = [x.as_integer_ratio() for x in q]
    unit = max(den for _, den in fractions)
    counts = [num * (unit // den) for num, den in fractions]
    prefix = 0
    running = bound = 0.0
    for j in order:
        rates[j] = 2 * prefix + counts[j]
        # Subtract the repeated-token atom from BOTH sides before differencing.
        gaps[j] = 2 * (prefix / unit) * q[j] - Z * goal[j]
        prefix += counts[j]
        running += gaps[j]
        bound = max(bound, running)
        if gaps[j] < 0:
            queue.append(j)
        while exchange and queue and gaps[j] > 0:
            i = queue[0]
            flow = min(-gaps[i], gaps[j])
            denom = (rates[j] - rates[i]) / unit
            w = flow / denom
            edges.append((i, j, w))
            rows[i].append((rank_of[j], w / q[i]))
            rows[j].append((rank_of[i], w / q[j]))
            gaps[i] += flow
            gaps[j] -= flow
            if gaps[i] >= 0:
                queue.popleft()
    keep, residual = [], list(goal)
    sparse = []
    for i, row in enumerate(rows):
        stay = 1.0 - fsum(v for _, v in row)
        if stay < -1e-8:
            raise ArithmeticError("unstable exchange mass")
        row.append((rank_of[i], max(0.0, stay)))
        total = fsum(v for _, v in row)
        sparse.append(tuple((k, v / total) for k, v in sorted(row) if v > 0))
        keep.append(Z * goal[i] / (Z * goal[i] + gaps[i]) if gaps[i] > 0 else 1.0)
        residual[i] = max(0.0, -gaps[i]) / Z
    residual.append(1.0 - reach)
    if fsum(residual) == 0:
        residual = list(goal) + [1.0 - reach]
    return Plan(
        q,
        p,
        Z,
        tuple(sparse),
        tuple(keep),
        _normalize(residual),
        tuple(edges),
        max(0.0, 1.0 - bound / Z),
        reach,
    )
