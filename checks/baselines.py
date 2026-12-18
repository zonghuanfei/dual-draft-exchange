"""Independent rational enumeration of the local baseline transitions.

The final two atoms mean off-support target output and virtual parent failure.
Widths one, two and three are covered.
"""

from fractions import Fraction as F
from itertools import permutations, product


def normalize(w):
    s = sum(w)
    return [F(i, s) for i in w]


def integrate(q, p, k, u, successive):
    n = len(q)
    target = [v * u for v in p] + [1 - u]
    law = [F(0)] * len(target)
    total = F(0)
    seq = (
        permutations(range(n), k)
        if successive
        else (tuple(range(k - 1)) + (i,) for i in range(k - 1, n))
    )
    for observed in seq:
        r = target.copy()
        assigned = [F(0)] * k
        survival = F(1)
        w = F(1)
        if successive:
            t = q.copy()
            for j, c in enumerate(observed):
                z = normalize(t)
                w *= z[c]
                scale = sum(r)
                hit = min(F(1), r[c] / (scale * z[c])) if scale else F(0)
                assigned[j] = hit * survival
                survival -= assigned[j]
                r[:n] = [max(F(0), v - scale * b) for v, b in zip(r, z)]
                t[c] = F(0)
        else:
            last = observed[-1]
            z = normalize([F(0)] * (k - 1) + q[k - 1 :])
            w = z[last]
            hit = min(F(1), r[last] / z[last])
            assigned[-1] = hit
            r[:n] = [max(F(0), v - b) for v, b in zip(r, z)]
            denom = sum(r)
            for j, c in enumerate(observed[:-1]):
                assigned[j] = (1 - hit) * r[c] / denom if denom else F(0)
                r[c] = F(0)
            survival = 1 - sum(assigned)
        assert min(assigned) >= 0 and survival >= 0 and sum(assigned) + survival == 1
        for j, c in enumerate(observed):
            law[c] += w * assigned[j]
        if survival:
            corr = normalize(r)
            for i, b in enumerate(corr):
                law[i] += w * survival * b
        total += w
    assert total == 1 and law == target
    return 1


if __name__ == "__main__":
    count = 0
    for q in ([4, 3, 2, 1], [1, 1, 1, 1], [1000, 10, 1, 1]):
        for p in product(range(2), repeat=5):
            if not sum(p):
                continue
            for k, u, s in product((1, 2, 3), (F(0), F(1, 5), F(2, 3), F(1)), (True, False)):
                count += integrate(normalize(q), normalize(p), k, u, s)
    print(count, "exact local marginal checks passed")
