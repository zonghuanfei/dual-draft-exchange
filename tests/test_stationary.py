"""Sanity checks on the stationary construction with no numerical dependencies."""

import unittest
from dual_draft import build_plan


class StationaryExamples(unittest.TestCase):
    def test_six_token_example(self):
        p = [x / 15000 for x in (0, 850, 3253, 3280, 3430, 4187)]
        plan = build_plan([1 / 6] * 6, p)
        self.assertAlmostEqual(plan.optimum, 0.99)
        self.assertEqual(sum(m > 1e-13 for i, j, m in plan.edges), 3)
        for i in range(6):
            y = sum(
                plan.conditional(a, b)[i] / 30
                for a in range(6)
                for b in range(6)
                if a != b
            )
            self.assertAlmostEqual(y, p[i])

    def test_three_token_tight_example(self):
        plan = build_plan([1 / 3] * 3, [0.32, 0.33, 0.35])
        self.assertAlmostEqual(plan.optimum, 1)
        self.assertEqual(len(plan.edges), 2)
