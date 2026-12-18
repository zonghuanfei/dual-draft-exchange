"""Check the full finite-set law independently of the prefix optimizer."""

from itertools import combinations
from math import prod
import unittest
import importlib.util

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Install NumPy")

import numpy as np
from dual_draft.path import PathPlan, draw_cps
from dual_draft import proposal


def exhaustive(q, p, k):
    q = np.array(q, dtype=float)
    p = np.array(p, dtype=float)
    p /= p.sum()
    sets = list(combinations(range(len(q)), k))
    weights = np.array([prod(q[i] for i in s) for s in sets])
    weights /= weights.sum()
    plan = PathPlan(q, p, k)
    marginal = np.zeros_like(p)
    hit = 0.0
    for s, w in zip(sets, weights):
        y = plan.conditional(s)
        np.testing.assert_allclose(y, plan.conditional(s[::-1]), atol=1e-11, rtol=0)
        assert y.min() >= 0 and abs(y.sum() - 1) < 1e-11
        marginal += w * y
        hit += w * sum(y[i] for i in s)
    # Test every containment cut. Outside target atoms cannot tighten the bound.
    gap = 0.0
    for mask in range(1 << len(q)):
        available = {i for i in range(len(q)) if mask >> i & 1}
        gap = max(
            gap,
            sum(w for s, w in zip(sets, weights) if available.issuperset(s))
            - sum(p[i] for i in available),
        )
    np.testing.assert_allclose(marginal, p, rtol=0, atol=2.0e-11)
    np.testing.assert_allclose([hit, plan.optimal], 1 - gap, rtol=0, atol=2.0e-11)


class PathTests(unittest.TestCase):
    def test_marginals_and_all_cuts(self):
        rng = np.random.default_rng(1504)
        for n in range(1, 7):
            for k in range(1, n + 1):
                for q, p in [
                    (np.ones(n), np.ones(n)),
                    (np.ones(n), np.r_[np.zeros(n), 1.0]),
                    (rng.integers(1, 8, n), rng.integers(1, 9, n + 2)),
                    (rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(n + 1))),
                ]:
                    with self.subTest(n=n, k=k):
                        exhaustive(q, p, k)

    def test_draw_law(self):
        rng = np.random.default_rng(51)
        hits = np.zeros(3)
        for _ in range(6000):
            pair = draw_cps([4.0, 2.0, 1.0], 2, rng)
            self.assertEqual(len(set(pair)), 2)
            hits[pair] += 1
        np.testing.assert_allclose(hits / 6000, [12 / 14, 10 / 14, 6 / 14], atol=0.025)

    def test_infeasible_inputs(self):
        p = PathPlan([3, 2, 1], [0.2, 0.3, 0.5], 2)
        for ids in [[-1, 1], [1, 1], [1.8, 0], [3, 0], [[0, 1]], [0]]:
            with self.assertRaises(ValueError):
                p.branches(ids)
        for k in [0, 4, True, 1.5]:
            with self.assertRaises(ValueError):
                PathPlan([1, 2, 3], [1, 1, 1], k)
        for q in [[], [0, 1], [-1, 2], [1, np.nan], [np.inf, 2]]:
            with self.assertRaises(ValueError):
                proposal(q, 1)
        with self.assertRaises(ValueError):
            PathPlan([1, 1], [1], 1)
