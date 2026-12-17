"""Small exact support-rank checks. No sampling, no numerical rank thresholds."""

from itertools import combinations, permutations
import math, json


def rank(A):
    if not A:
        return 0
    rows = [row[:] for row in A]
    r = 0
    for j in range(len(rows[0])):
        k = next((i for i in range(r, len(rows)) if rows[i][j]), None)
        if k is None:
            continue
        rows[r], rows[k] = rows[k], rows[r]
        for i in range(r + 1, len(rows)):
            if rows[i][j]:
                x, y = rows[r][j], rows[i][j]
                v = [x * b - y * a for a, b in zip(rows[r], rows[i])]
                g = math.gcd(*v) or 1
                rows[i] = [a // g for a in v]
        r += 1
    return r


def dims(n, A):
    # Divergence B e = 0. Marginal variation at token i is a constant
    # times sum_j (j-i) e_ij when ranks are numbered 0..n-1.
    B = [[int(i == k) - int(j == k) for i, j in A] for k in range(n)]
    V = [[(j - i) * int(i == k) for i, j in A] for k in range(n)]
    return rank(B + V) - rank(B)


def run(n):
    items = list(permutations(range(n), 2))
    total = 0
    maximum = 0
    for A in combinations(items, 2 * n - 3):
        dim = dims(n, A)
        total += 1
        maximum = max(maximum, dim)
        assert dim < n - 1
    tree = [(i, j) for i, j in items if abs(j - i) == 1]
    assert len(tree) == 2 * n - 2 and dims(n, tree) == n - 1
    return dict(n=n, patterns=total, max_dim=maximum, bidirected_path_dim=n - 1)


if __name__ == "__main__":
    arr = [run(n) for n in (3, 4, 5)]
    print(arr)
    open("support.json", "w").write(json.dumps(arr, indent=2))
