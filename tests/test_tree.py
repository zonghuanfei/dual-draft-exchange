import unittest
import numpy as np
from dual_draft import allocate, next_depth, PathPlan


class TreeTest(unittest.TestCase):
    def test_figure_1(self):
        q = [1, 1, 1]
        p = [1, 2, 3]
        laws = []
        for ids, expected in [([0, 1], [5, 11]), ([0, 2], [3, 13]), ([1, 2], [5, 11])]:
            z = allocate(q, p, ids)
            np.testing.assert_allclose(z.mass, np.array(expected) / 16)
            laws.append(z.conditional(ids))
        np.testing.assert_allclose(np.mean(laws, axis=0), [1 / 6, 1 / 3, 1 / 2, 0])
        z = allocate(q, p, [0, 2])
        children = [([1, 3], [1, 0], 1), ([1], [1], 1)]
        self.assertAlmostEqual(next_depth(z, children), 1)

        def value(a):
            # Check the two perfectly valid conditional allocations directly.
            m = [1, 1 - a]
            u = [a, 1]
            return sum(
                rem * PathPlan(q, np.r_[prob * np.array(p), 1 - prob], k).optimal
                for (q, p, k), rem, prob in zip(children, m, u)
            )

        self.assertAlmostEqual(value(3 / 16), 1)
        self.assertAlmostEqual(3 / 8 * value(0.5) + 5 / 8 * value(0), 29 / 32)
        self.assertAlmostEqual(next_depth(z, [([1], [1, 3], 1), ([1], [1], 1)]), 55 / 64)

    def test_conditional_mass(self):
        for u in [0, 0.052, 0.5, 1]:
            ids = [2, 1, 0]
            a = allocate([1, 2, 3, 4], [2, 4, 1, 2, 1], ids, u)
            b = PathPlan([1, 2, 3, 4], np.r_[u * np.array([0.2, 0.4, 0.1, 0.2, 0.1]), 1 - u], 3)
            np.testing.assert_allclose(a.mass, a.remaining * a.reach, atol=1e-13)
            np.testing.assert_allclose(a.conditional(ids), b.conditional(ids), atol=1e-13)
            self.assertAlmostEqual(np.prod(1 - a.reach), a.backoff)
            if not u:
                self.assertAlmostEqual(a.correction[-1], 1)
        with self.assertRaises(ValueError):
            allocate([1, 1], [1, 1], [0, 1], 1.1)
