"""Independent finite enumeration. No downloads, random models or external packages."""

import itertools
import random
import unittest
from math import fsum
from dual_draft import build_plan, odds_weights, propose


def exact_marginal(plan):
    law = [0.0] * (len(plan.target) + 1)
    hit = 0.0
    for i, j in itertools.permutations(range(len(plan.q)), 2):
        weight = plan.q[i] * plan.q[j] / plan.Z
        probs = plan.conditional(i, j)
        assert min(probs) >= 0 and abs(fsum(probs) - 1) < 1e-10
        for k, v in enumerate(probs):
            law[k] += weight * v
        hit += weight * (probs[i] + probs[j])
    return law, hit


def subset_bound(plan):
    # Enumerate every subset using explicit pair masses. No rank or prefix formula.
    gap = 0.0
    for mask in range(1 << len(plan.q)):
        sub = [i for i in range(len(plan.q)) if mask & (1 << i)]
        inside = fsum(plan.q[i] * plan.q[j] / plan.Z for i, j in itertools.permutations(sub, 2))
        gap = max(gap, inside - plan.reach * fsum(plan.target[i] for i in sub))
    return 1.0 - gap


class TestExchange(unittest.TestCase):
    def test_law_and_bound(self):
        rng = random.Random(71281)
        for n in range(2, 8):
            for k in range(40):
                q = [rng.expovariate(1) for _ in range(n)]
                p = [rng.expovariate(1) for _ in range(n + (k % 3))]
                if k % 4 == 0:
                    p[0] = 0
                if k == 1:
                    p = [1.0] + [0.0] * (n - 1)
                if k == 2:
                    p = [0.0] * n + [1.0]
                reach = [1.0, 0.0, rng.random(), 0.05][k % 4]
                for enabled in (False, True):
                    plan = build_plan(q, p, exchange=enabled, reach=reach)
                    law, hit = exact_marginal(plan)
                    ref = [reach * v for v in plan.target] + [1.0 - reach]
                    self.assertLess(max(abs(v - u) for v, u in zip(law, ref)), 1e-10)
                    self.assertLessEqual(len(plan.edges), n - 1)
                    best = subset_bound(plan)
                    self.assertAlmostEqual(plan.optimum, best, places=10)
                    if enabled:
                        self.assertAlmostEqual(hit, best, places=10)
                    else:
                        self.assertEqual(len(plan.edges), 0)
                        self.assertLessEqual(hit, best + 1e-10)

    def test_three_tokens(self):
        for enabled, goal in [(True, 1.0), (False, 5 / 6)]:
            plan = build_plan([1, 1, 1], [1, 1, 1], exchange=enabled)
            self.assertAlmostEqual(exact_marginal(plan)[1], goal)

    def test_ordered_sampler(self):
        rng = random.Random(891)
        q = [0.5, 0.3, 0.2]
        plan = build_plan(q, [0.5, 0.1, 0.3, 0.1])
        count = [[0] * 3 for _ in q]
        y = [0] * 4
        for _ in range(30000):
            a, b = propose(q, rng)
            self.assertNotEqual(a, b)
            count[a][b] += 1
            y[plan.sample(a, b, rng)] += 1
        for i, j in itertools.permutations(range(3), 2):
            self.assertAlmostEqual(count[i][j] / 30000, q[i] * q[j] / plan.Z, delta=0.012)
        for a, b in zip(y, plan.target):
            self.assertAlmostEqual(a / 30000, b, delta=0.012)

    def test_near_degenerate(self):
        for preserve in (False, True):
            q = odds_weights([1 - 1e-9, 8e-10, 2e-10], preserve_tail=preserve)
            plan = build_plan(q, [0.1, 0.5, 0.4])
            law, hit = exact_marginal(plan)
            self.assertAlmostEqual(hit, subset_bound(plan), places=8)
            self.assertAlmostEqual(law[0], 0.1, places=8)

    def test_input_validation(self):
        for q in ([], [1], [0, 1], [-1, 3], [1, float("nan")]):
            with self.assertRaises(ValueError):
                build_plan(q, [1, 1])
        with self.assertRaises(ValueError):
            build_plan([1, 1], [1])
        with self.assertRaises(ValueError):
            build_plan([1, 1], [1, 1]).conditional(0, 0)


if __name__ == "__main__":
    unittest.main()
