"""Independent exhaustive conditional verification at every stored top-32 prefix."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from inputs import *
from exact import prepare
from flow_reference import solve
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import csv
from functools import lru_cache


@lru_cache(None)
def incidence(n):
    i, j = np.triu_indices(n, 1)
    m = len(i)
    idx = np.arange(2 * m)
    mat = coo_matrix(
        (
            np.ones(4 * m),
            (np.r_[idx // 2, m + np.column_stack([i, j]).ravel()], np.tile(idx, 2)),
        ),
        shape=(m + n, 2 * m),
    )
    return i, j, mat.tocsr(), -np.ones(2 * m)


def lp(W, p):
    i, j, A, c = incidence(len(p))
    scale = 1e6
    b = np.r_[2 * W[i, j], p] * scale
    sol = linprog(
        c,
        A_ub=A,
        b_ub=b,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-8,
            "dual_feasibility_tolerance": 1e-8,
        },
    )
    assert sol.success, sol.message
    return -sol.fun / scale


def dense(q, p, W, mode):
    n = len(p)
    if mode < 2:
        order, Z, rem, edges, before = prepare(q, p, mode == 1)
        u = q[order]
        t = p[order]
        s = u + Z * t / u
        alt = s + rem / u
        K = np.diag(u)
        for i, j, r in edges:
            i = int(i)
            j = int(j)
            K[i, j] += r
            K[j, i] += r
            K[i, i] -= r
            K[j, j] -= r
        K /= u[:, None]
        assert K.min() > -1.0e-8
        assert np.max(abs(K.sum(1) - 1)) < 1e-9
        assert np.max(abs(u @ K - u)) < 1e-9
        K = K[np.argsort(order)]
        win = K @ np.cumsum(K, axis=1).T
        surplus = rem[np.argsort(order)] / Z
        ne = int((edges[:, 2] > 1e-13).sum())
        mindif = np.diff(alt).min()
        assert ne <= n - 1
        if mode == 1:
            assert mindif >= -1e-9
    else:
        loss, cut, F = solve(W, p)
        assert abs(loss - W[np.ix_(cut, cut)].sum() + p[cut].sum()) < 1e-9
        win = np.divide(F, 2 * W, out=np.zeros_like(F), where=W > 0)
        surplus = F.sum(1) - p
        ne = 0
        mindif = 0.0
    v = (W * (win + 1 - win.T)).sum(1)
    assert abs(v - p - surplus).max() < 1.0e-9
    keep = np.ones(n)
    keep[v > p] = p[v > p] / v[v > p]
    left = win * keep[:, None]
    right = (1 - win) * keep[None, :]
    rem = np.r_[np.maximum(p - v, 0.0), max(0.0, 1.0 - p.sum())]
    rejection = 1 - left - right
    res = rem / max(1.0e-30, rem.sum())
    y = np.r_[(W * (left + right.T)).sum(1), 0] + (W * rejection).sum() * res
    err = abs(y - np.r_[p, 1.0 - p.sum()]).max()
    a = left + rejection * res[:-1, None]
    b = right + rejection * res[None, :-1]
    hit = (W * (a + b)).sum()
    assert min(a.min(), b.min(), (1 - a - b)[W > 0].min()) > -1.0e-8
    assert err < 1e-9 and abs(hit - (1 - np.maximum(surplus, 0.0).sum())) < 1e-9
    return np.stack([a, b, 1 - a - b]), hit, err, ne, mindif


def single(q, p, with_lp=True):
    W = np.outer(q, q)
    np.fill_diagonal(W, 0)
    Z = W.sum()
    W /= Z
    ix = np.argsort(p / q, kind="stable")
    Q = q[ix]
    X = p[ix]
    loss = np.cumsum(2 * Q * np.r_[0.0, np.cumsum(Q)[:-1]] / Z - X)
    alpha = 1.0 - max(0.0, loss.max())
    sol = [dense(q, p, W, m) for m in range(3)]
    vals = [s[1] for s in sol] + [alpha]
    if with_lp:
        vals.append(lp(W, p))
    assert np.ptp(vals) < 1e-8, vals
    A, B, C = [s[0] for s in sol]
    return dict(
        accept=alpha,
        spread=np.ptp(vals),
        max_margin=max(s[2] for s in sol),
        edges=sol[0][3],
        projected_edges=sol[1][3],
        min_spacing=sol[0][4],
        branch_tv=0.5 * (W * abs(A - B)).sum(),
        flow_tv=0.5 * (W * abs(A - C)).sum(),
        lp_error=abs(alpha - vals[-1]),
    )


def main():
    allrows = []
    for tag in tags:
        q, p = compare(tag)
        rows = [
            dict(model=tag, row=i, **single(a, b)) for i, (a, b) in enumerate(zip(q, p))
        ]
        mean = np.mean([v["accept"] for v in rows])
        old = json.loads((archive.parent / f"paired_{tag}.json").read_text("utf8"))[
            "1.0"
        ]["odds"]
        assert abs(mean - old) < 1.0e-9, (tag, mean, old)
        print(
            tag,
            mean,
            "errors",
            max(r["spread"] for r in rows),
            max(r["max_margin"] for r in rows),
            "diff",
            sum(v["branch_tv"] > 1e-8 for v in rows),
            "avg",
            np.mean([v["branch_tv"] for v in rows]),
            "inversions",
            sum(v["min_spacing"] < -1e-8 for v in rows),
            flush=True,
        )
        allrows += rows
    with open("solver_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    rng = np.random.default_rng(479677)
    for n in [3, 4, 6, 8, 16, 32]:
        vals = []
        for j in range(100):
            u = rng.dirichlet(np.ones(n))
            A = np.outer(u, u)
            np.fill_diagonal(A, 0)
            A /= A.sum()
            R = rng.uniform(0, 1, (n, n))
            T = (R + 1 - R.T) * A
            r = single(u, T.sum(1), False)
            assert r["accept"] > 1 - 1.0e-9
            vals.append(r["branch_tv"])
        print("perfect", n, max(vals))
        assert max(vals) < 1e-8
    u = np.ones(6) / 6
    s = np.array(
        [1 / 6, 0.45, 1.251, 1.26, 1.31, 6 - (1 / 6 + 0.45 + 1.251 + 1.26 + 1.31)]
    )
    p = (u * s - u * u) / (1 - u @ u)
    print(s, p, single(u, p))
    for m in [False, True]:
        order, Z, rem, edges, before = prepare(u, p, m)
        print(s + rem / u, edges)


if __name__ == "__main__":
    main()
