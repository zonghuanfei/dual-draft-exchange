"""Exact arithmetic. Rebuild G from the path equations by Gaussian elimination,
including contracted equal-slope edges. Explicitly sum all interval contributions.
Use all subsets as an independent Hall bound. Also check strict two-layer example."""

from fractions import Fraction as F
from itertools import combinations, product
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dual_draft.path import PathPlan as Plan


def normalize(a):
    return [F(i, sum(a)) for i in a]


def inv(M):
    n = len(M)
    A = [row + [F(i == j) for j in range(n)] for i, row in enumerate(M)]
    for i in range(n):
        A[i] = [x / A[i][i] for x in A[i]]
        for j in range(n):
            if i != j:
                A[j] = [u - A[j][i] * v for u, v in zip(A[j], A[i])]
    return [r[n:] for r in A]


def case(Q, P, k):
    q = normalize(Q)
    p = normalize(P)
    n = len(q)
    seq = sorted(range(n), key=lambda i: p[i] / q[i])
    q = [q[i] for i in seq]
    x = [p[i] for i in seq] + p[n:]
    ss = list(combinations(range(n), k))
    mu = normalize([prod(q[i] for i in S) for S in ss])
    b = [sum((w for S, w in zip(ss, mu) if S[-1] == j), F(0)) for j in range(n)]
    # Locate the next support point of the upper envelope directly.
    a = 0
    v = []
    while a < n:
        slope, stop = max(
            ((sum(b[a:r]) - sum(x[a:r])) / sum(q[a:r]), r) for r in range(a + 1, n + 1)
        )
        v.extend(x[i] + q[i] * slope for i in range(a, stop))
        a = stop
    s = [y / z for y, z in zip(v, q)]
    D = [sum(v[:i]) - sum(b[:i]) for i in range(1, n)]
    assert min(D) >= 0 and min(v) >= 0 and s == sorted(s)
    ids = [0]
    edges = []
    for j, d in enumerate(D):
        step = s[j + 1] - s[j]
        merge = d > 0 and step == 0
        if not merge:
            edges.append(d / step if d else F(0))
        ids.append(ids[-1] + int(not merge))
    m = ids[-1] + 1
    M = [[F(0) for i in range(m)] for j in range(m)]
    for i, c in zip(ids, q):
        M[i][i] += c
    for i, c in enumerate(edges):
        M[i][i] += c
        M[i + 1][i + 1] += c
        M[i + 1][i] -= c
        M[i][i + 1] -= c
    T = inv(M)

    def G(i, j):
        return T[ids[i]][ids[j]] if i >= 0 and j < n else F(0)

    W = {
        (l, r): G(l, r) - G(l - 1, r) - G(l, r + 1) + G(l - 1, r + 1)
        for l in range(n)
        for r in range(l, n)
    }
    assert min(W.values()) >= 0
    for j in range(n):
        assert sum(q[i] * G(i, j) for i in range(n)) == 1
        assert sum(b[i] * G(i, j) for i in range(n)) == s[j]
    deficit = [max(F(0), u - y) for u, y in zip(x, v + [F(0)] * (len(x) - n))]
    margin = [F(0)] * len(x)
    hit = F(0)
    record = {}
    e = 0.0
    fast = Plan(Q, P, k)
    for S, weight in zip(ss, mu):
        j = S[-1]
        winners = [F(0)] * n
        for (l, r), w in W.items():
            if not l <= j <= r or not w:
                continue
            sel = [i for i in S if l <= i]
            d = (sum(q[l : r + 1]) - sum(q[i] for i in sel)) / len(sel)
            for i in sel:
                winners[i] += w * (q[i] + d)
        assert sum(winners) == 1 and min(winners) >= 0
        row = [u * min(1, x[i] / v[i]) if v[i] else F(0) for i, u in enumerate(winners)] + [
            F(0)
        ] * (len(x) - n)
        if sum(deficit):
            rest = 1 - sum(row)
            row = [y + rest * z / sum(deficit) for y, z in zip(row, deficit)]
        assert sum(row) == 1
        alt = fast.conditional([seq[i] for i in S])
        e = max(
            e, max(abs(float(y) - alt[i]) for i, y in zip(seq + list(range(n, len(x))), row))
        )
        margin = [m + weight * y for m, y in zip(margin, row)]
        hit += weight * sum(row[i] for i in S)
        record[S] = row
    bound = 1 - max(
        sum(w for S, w in zip(ss, mu) if set(S) <= set(A)) - sum(x[i] for i in A)
        for size in range(n + 1)
        for A in combinations(range(n), size)
    )
    assert margin == x and bound == hit and e < 1e-11
    return e, record, W


def main():
    count = 0
    err = 0.0
    sets = 0
    for i in range(1, 6):
        for Q in [(1, 1, 1, 1), (1, 2, 3, 5), (1, 5, 2, 2)]:
            for P in product(range(3), repeat=4):
                if sum(P) == 0 and i < 3:
                    continue
                k = (i - 1) % 4 + 1
                e, *_ = case(Q, (*P, int(i >= 3)), k)
                count += 1
                sets += len(list(combinations(range(4), k)))
                err = max(err, e)
    _, table, W = case([1, 1, 1], [1, 2, 3], 2)
    t = table[(0, 2)][0]
    assert W[(0, 2)] == F(3, 8) and t == F(3, 16)
    hit = lambda a: min(a, F(1, 4)) + 1 - a
    sampled = W[(0, 2)] * hit(F(1, 2)) + (1 - W[(0, 2)]) * hit(F(0))
    assert sampled == F(29, 32) and hit(t) == 1
    result = dict(
        exact_cases=count,
        exact_sets=sets,
        max_cpu_difference=err,
        interval_mass=str(W[(0, 2)]),
        left_branch=str(t),
        second_sampled=str(sampled),
        second_integrated=str(hit(t)),
    )
    print(result)


if __name__ == "__main__":
    main()
