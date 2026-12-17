"""A sufficient test for exact, sort-free two-candidate verification.

The choice of plan uses the distributions at the prefix, never the realized pair.
See docs/certificate.md for the bound, the split, and the terminal-layer guarantee.
"""

from dataclasses import dataclass
from math import fsum
from random import Random
from typing import Sequence

from .exchange import Plan, _draw, _normalize, build_plan


@dataclass(frozen=True)
class RoutedPlan:
    """A probability kernel at one prefix. The last output is the virtual event."""

    q: tuple[float, ...]
    target: tuple[float, ...]
    Z: float
    reach: float
    path: str
    optimum: float
    high: tuple[bool, ...] = ()
    ratios: tuple[float, ...] = ()
    residual: tuple[float, ...] = ()
    fallback: Plan | None = None

    def conditional(self, a: int, b: int) -> tuple[float, ...]:
        if self.fallback is not None:
            return self.fallback.conditional(a, b)
        if not (0 <= a < len(self.q) and 0 <= b < len(self.q) and a != b):
            raise ValueError("expected two different tokens on draft support")
        if self.path == "skip":
            return self.residual
        ha, hb = self.high[a], self.high[b]
        if ha or hb:
            left, right = (0.5, 0.5) if ha and hb else (float(ha), float(hb))
        else:
            left, right = self.ratios[a], self.ratios[b]
        row = [max(0.0, 1 - left - right) * v for v in self.residual]
        row[a] += left
        row[b] += right
        return tuple(row)

    def sample(self, a: int, b: int, rng: Random) -> int | None:
        out = _draw(self.conditional(a, b), rng)
        return None if out == len(self.target) else out


def _others(values: tuple[float, ...]) -> tuple[float, ...]:
    """Sum the other atoms without subtracting a dominant item from the total."""
    k = max(range(len(values)), key=values.__getitem__)
    rest = fsum(v for i, v in enumerate(values) if i != k)
    return tuple(rest if i == k else values[k] + (rest - v) for i, v in enumerate(values))


def build_routed_plan(
    weights: Sequence[float],
    target: Sequence[float],
    *,
    reach: float = 1.0,
    policy: str = "last",
    terminal: bool = False,
) -> RoutedPlan:
    """Build a plan before inspecting a pair sampled by propose(weights, rng).

    All policies skip zero reach. 'prune' otherwise runs exchange. 'last' tries
    the full certificate only at parents of leaves (pass terminal=True there).
    'ratio' and 'route' try the basic and full tests at every depth, respectively.
    The direct path is linear in the input size. Failure uses sparse exchange.
    """
    if policy not in ("prune", "last", "ratio", "route"):
        raise ValueError("unknown verification policy")
    q, p = _normalize(weights, positive=True), _normalize(target)
    n = len(q)
    if n < 2 or len(p) < n or not 0 <= reach <= 1:
        raise ValueError("check support sizes and reach in [0, 1]")
    parts = tuple(v * other for v, other in zip(q, _others(q)))
    Z = fsum(parts)
    if Z < 1e-14:
        raise ValueError("ill-conditioned weights: use a less concentrated proposal")
    if reach == 0:
        return RoutedPlan(q, p, Z, reach, "skip", 0.0, residual=(0.0,) * len(p) + (1.0,))

    def exchange() -> RoutedPlan:
        plan = build_plan(weights, target, reach=reach)
        return RoutedPlan(
            plan.q, plan.target, plan.Z, reach, "exchange", plan.optimum, fallback=plan
        )

    if policy == "prune" or (policy == "last" and not terminal):
        return exchange()
    x = tuple(reach * v for v in p)
    inc = tuple(2 * v / Z for v in parts)
    high = tuple(policy != "ratio" and x[i] >= inc[i] > 0 for i in range(n))
    low_other = _others(tuple(0.0 if h else v for h, v in zip(high, q)))
    high_other = _others(tuple(v if h else 0.0 for h, v in zip(high, q)))
    residual = [0.0] * n + list(x[n:]) + [1.0 - reach]
    ratios = [0.0] * n
    first = second = 0.0
    for i in range(n):
        if high[i]:
            residual[i] = x[i] - inc[i] + q[i] * high_other[i] / Z
            continue
        capacity = 2 * q[i] * low_other[i] / Z
        if capacity <= 0 and x[i] > 0:
            return exchange()
        r = x[i] / capacity if capacity > 0 else 0.0
        ratios[i] = r
        if r >= first:
            first, second = r, first
        elif r > second:
            second = r
    if first + second > 1.0 - 1e-12:
        return exchange()
    missing = fsum(residual)
    if missing == 0:
        # Numerical boundary. Avoid dividing by zero on an unused correction.
        return exchange()
    return RoutedPlan(
        q,
        p,
        Z,
        reach,
        "saturated" if any(high) else "direct",
        max(0.0, 1.0 - missing),
        high,
        tuple(ratios),
        _normalize(residual),
    )
