"""Ordered tree propagation for the integrated CPS allocation."""

from dataclasses import dataclass
import numpy as np
from .path import PathPlan, _vector


@dataclass(frozen=True)
class Allocation:
    """All arrays of length k use the supplied order; correction ends with failure."""

    mass: np.ndarray
    remaining: np.ndarray
    reach: np.ndarray
    correction: np.ndarray
    backoff: float
    optimal_hit: float

    def conditional(self, observed):
        """Conditional law with one virtual failure entry at the end."""
        y = self.backoff * self.correction
        y[np.asarray(observed)] += self.mass
        return y


def allocate(weights, target, observed, incoming=1.0):
    """Eqs. (8)–(10). Pass normalized or unnormalized CPS weights, not raw logits.

    The first len(weights) positions of target align with draft tokens.
    Outside targets, if any, follow them. A virtual rejection atom is appended.
    Pass reach[i] to child i and resolve successes in the supplied sibling order.
    """
    if not 0 <= incoming <= 1:
        raise ValueError("incoming probability must be in [0, 1]")
    p = _vector(target)
    plan = PathPlan(weights, np.r_[incoming * p, 1 - incoming], len(observed))
    x, backoff = plan.branches(observed)
    m = np.maximum(0.0, 1 - np.r_[0.0, np.cumsum(x[:-1])])
    u = np.divide(x, m, out=np.zeros_like(x), where=m > 0).clip(0.0, 1.0)
    return Allocation(x, m, u, plan.residual, backoff, plan.optimal)


def next_depth(allocation, children):
    """Expected extra hit from fresh CPS children with fixed quotas and order.

    Each child is (weights, target, k). Use None for a leaf. No grandchild
    sample is needed to evaluate Eq. (11).
    """
    if len(children) != len(allocation.mass):
        raise ValueError("one child specification per sibling")
    total = 0.0
    for child, u, m in zip(children, allocation.reach, allocation.remaining):
        if child is None or u == 0 or m == 0:
            continue
        q, p, k = child
        plan = PathPlan(q, np.r_[u * _vector(p), 1 - u], k)
        total += m * plan.optimal
    return float(total)
