"""Check both routed paths against the subset bound without using the exchange solver."""

import unittest
from itertools import permutations
from math import fsum
from random import Random
from unittest.mock import patch

from dual_draft import build_plan, build_routed_plan


class CertificateTests(unittest.TestCase):
    def audit(self, q, p, reach, policy, terminal):
        plan = build_routed_plan(q, p, reach=reach, policy=policy, terminal=terminal)
        n = len(q)
        weights = {(a, b): q[a] * q[b] for a, b in permutations(range(n), 2)}
        z = fsum(weights.values())
        expected = [reach * v / fsum(p) for v in p] + [1 - reach]
        marginal = [0.0] * len(expected)
        hits = 0.0
        for (a, b), weight in weights.items():
            row = plan.conditional(a, b)
            self.assertEqual(len(row), len(expected))
            self.assertGreaterEqual(min(row), 0.0)
            self.assertAlmostEqual(fsum(row), 1, places=11)
            hits += weight / z * (row[a] + row[b])
            for k, val in enumerate(row):
                marginal[k] += weight / z * val
        for found, wanted in zip(marginal, expected):
            self.assertAlmostEqual(found, wanted, places=10)
        miss = 0.0
        for mask in range(1 << n):
            subset = {i for i in range(n) if mask >> i & 1}
            inside = fsum(w for (a, b), w in weights.items() if a in subset and b in subset)
            miss = max(miss, inside / z - fsum(expected[i] for i in subset))
        self.assertAlmostEqual(hits, 1 - miss, places=10)
        self.assertAlmostEqual(plan.optimum, hits, places=10)
        return plan.path

    def test_subset_bound(self):
        rng = Random(33537)
        paths = set()
        for n in range(2, 9):
            for k in range(40):
                q = [10 ** rng.uniform(-2, 1) for _ in range(n)]
                p = [rng.random() ** 3 for _ in range(n + k % 3)]
                reach = [0.0, 0.05, rng.random(), 1.0][k % 4]
                for policy in ("prune", "last", "route", "ratio"):
                    paths.add(self.audit(q, p, reach, policy, k % 3 != 0))
        self.assertEqual(paths, {"direct", "exchange", "saturated", "skip"})

    def test_switch_before_observation(self):
        q, p = [1, 1, 1], [8, 1, 1]
        self.assertEqual(build_routed_plan(q, p).path, "exchange")
        self.assertEqual(build_routed_plan(q, p, policy="ratio").path, "exchange")
        with patch("dual_draft.certificate.build_plan", side_effect=AssertionError):
            plan = build_routed_plan(q, p, terminal=True)
            self.assertEqual(plan.path, "saturated")
            self.assertEqual(plan.conditional(0, 1), (1, 0, 0, 0))
            self.assertAlmostEqual(plan.conditional(1, 2)[0], 0.4)
            self.assertEqual(build_routed_plan(q, q, reach=0.4, terminal=True).path, "direct")
        # Exact equality is conservatively delegated to rank exchange in floating point.
        self.assertEqual(build_routed_plan(q, q, terminal=True).path, "exchange")

    def test_boundary_and_support(self):
        self.audit([1, 1], [1, 0], 1, "route", False)
        self.audit([0.0000001, 1, 0.0000003], [0, 1, 0, 2], 0.83, "route", True)
        self.audit([1, 2, 3], [0, 0, 0, 1], 1.0, "route", True)
        self.audit([1, 1, 1, 1, 1], [4, 4, 0, 0, 2], 1, "route", False)
        plan = build_routed_plan([1, 2], [1, 0], reach=0)
        self.assertIsNone(plan.sample(0, 1, Random(0)))
        with self.assertRaises(ValueError):
            plan.conditional(0, 0)
        for q, p, r in [
            ([1], [1], 1),
            ([0, 1], [1, 0], 1),
            ([1, 1], [1], 1),
            ([1, 1], [1, 2], -1),
            ([1, 1], [1, 2], 1.1),
        ]:
            with self.assertRaises(ValueError):
                build_routed_plan(q, p, reach=r)
        with self.assertRaises(ValueError):
            build_routed_plan([1, 1], [1, 1], policy="typo")

    def test_connected_witnesses(self):
        for n in range(4, 33):
            eps = 1 / (2 * n * n * (n - 1))
            target = [1 / n - (n - 1) * eps] + [1 / n + eps] * (n - 1)
            plan = build_plan([1] * n, target)
            self.assertAlmostEqual(plan.optimum, 1)
            edges = {(min(i, j), max(i, j)) for i, j, w in plan.edges if w > 0}
            self.assertEqual(len(edges), n - 1)
            seen = {0}
            for _ in range(n):
                for i, j in edges:
                    if i in seen or j in seen:
                        seen.update((i, j))
            self.assertEqual(len(seen), n)


if __name__ == "__main__":
    unittest.main()
