"""Figure 1. The marginal stays fixed while the next-depth hit rate changes."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dual_draft import PathPlan, allocate, next_depth


def main():
    q, p = [1, 1, 1], [1, 2, 3]
    laws = []
    for pair in ([0, 1], [0, 2], [1, 2]):
        node = allocate(q, p, pair)
        print("pair", pair, "branch masses", node.mass)
        laws.append(node.conditional(pair))
    np.testing.assert_allclose(np.mean(laws, axis=0), [1 / 6, 1 / 3, 1 / 2, 0])
    # Token IDs are zero based. The first child proposes the sole
    # target-supported token one quarter of the time. The other always hits.
    children = [([1, 3], [1, 0], 1), ([1], [1], 1)]
    integrated = next_depth(allocate(q, p, [0, 2]), children)

    def given(a):
        first = PathPlan([1, 3], [a, 0, 1 - a], 1)
        return first.optimal + 1 - a

    draw = (3 / 8) * given(1 / 2) + (5 / 8) * given(0)
    np.testing.assert_allclose([integrated, draw], [1, 29 / 32])
    print("Expected next-depth hits: integrated", integrated, "sampled", draw)


if __name__ == "__main__":
    main()
