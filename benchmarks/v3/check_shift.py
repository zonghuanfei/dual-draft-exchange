"""Two optimal rank-change problems over all symmetric matrices, with LP verification."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from minshift import prepare, batch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from inputs import *
import csv


def setup(q, p):
    z = (q * (1 - q)).sum()
    o = np.argsort(q + z * p / q, kind="stable")
    u = q[o]
    prev = np.r_[0.0, np.cumsum(u)[:-1]]
    h = u + 2 * prev
    d = 2 * u * prev - z * p[o]
    return u, h, d, z


def info(q, p, m):
    order, z, r, e, pre = prepare(q, p, m)
    u = q[order]
    h = u + 2 * pre
    d = u * 2 * pre - p[order] * z
    i, j = e[:, :2].T.astype(int)
    w = e[:, 2]
    L = np.maximum.accumulate(np.r_[0, d.cumsum()])[1:]
    diag = u - np.bincount(np.r_[i, j], np.tile(w, 2), minlength=len(u))
    assert min(diag) > -1e-9
    f = w * (h[j] - h[i])
    a = d + np.bincount(np.r_[i, j], np.r_[f, -f], minlength=len(u))
    c = np.maximum(a, 0).cumsum()
    assert (
        np.max(abs(a - r)) < 1.0e-9
        and min(c - L) > -1.0e-9
        and abs(c[-1] - L[-1]) < 1.0e-9
    )
    if m == 0:
        assert abs(c - L).max() < 1.0e-9
    return (
        float(w @ (2 - u[i] - u[j]) / z),
        float(2 * w.sum()),
        float((c - L).sum() / z),
        int((w > 1.0e-13).sum()),
    )


def opt(q, p, restrict, real=True):
    # v_i - p_i = (d_i + inflow - outflow)/Z. LP variables all off-diagonal entries and r^+.
    u, h, d, z = setup(q, p)
    n = len(u)
    i, j = np.triu_indices(n, 1)
    m = len(i)
    G = h[j] - h[i]
    L = np.maximum.accumulate(np.r_[0.0, np.cumsum(d)])
    ids = np.arange(m)
    t = np.arange(n)
    rows = np.r_[i, j, n + i, n + j, n + t, 2 * n + t * 0]
    cols = np.r_[ids, ids, ids, ids, m + t, m + t]
    values = np.r_[np.ones(2 * m), G, -G, -np.ones(n), np.ones(n)]
    A = coo_matrix((values, (rows, cols)), shape=(2 * n + 1, m + n)).tocsr()
    b = np.r_[u, -d, L[-1]]
    c = np.r_[(2 - u[i] - u[j]) / z if real else np.full(m, 2.0), np.zeros(n)]
    sc = 1e5
    bounds = (0, None)
    if restrict:
        bounds = [(0, None)] * m + [(0, x * sc) for x in np.diff(L)]
    sol = linprog(
        c,
        A_ub=A,
        b_ub=b * sc,
        method="highs",
        bounds=bounds,
        options={
            "primal_feasibility_tolerance": 1e-8,
            "dual_feasibility_tolerance": 1e-8,
        },
    )
    assert sol.success, sol.message
    return -0.0 + sol.fun / sc


def onedata(q, p, verify, synthetic=False):
    a, b, c = [info(q, p, m) for m in (0, 1, 2)]
    assert c[0] <= a[0] + 1.0e-8 and c[1] <= a[1] + 1.0e-8 and c[0] <= b[0] + 1.0e-8
    err = None
    if verify:
        errors = [
            abs(opt(q, p, t, real) - r[int(not real)])
            for t, r in ((True, a), (False, c))
            for real in ([True, False] if synthetic else [True])
        ]
        err = max(errors)
        assert err < 1.0e-8, (errors, q, p)
    return dict(
        fifo=a[0],
        pj=b[0],
        latest=c[0],
        proj_extra=b[2],
        latest_extra=c[2],
        fifo_edges=a[3],
        proj_edges=b[3],
        latest_edges=c[3],
        lp_gap=err,
    )


def run():
    rng = np.random.default_rng(550778)
    q, p = map(np.vstack, zip(*(compare(k) for k in tags)))
    a = []
    b = []
    for qt in q:
        j = qt * (1 - qt)
        k = rng.choice(len(qt), p=j / j.sum())
        v = qt.copy()
        v[k] = 0
        l = rng.choice(len(qt), p=v / v.sum())
        a.append(k)
        b.append(l)
    a = np.array(a)
    b = np.array(b)
    ar = [batch(q, p, a, b, mode) for mode in [0, 1, 3]]
    assert np.max(np.ptp(np.column_stack([r[:, 0] for r in ar]), axis=1)) < 1e-9
    np.savez(
        "node_reference.npz",
        in0=np.column_stack([q, p, a, b]),
        scan5=ar[0],
        iso7=ar[1],
        hull8=ar[1],
        min9=ar[2],
    )
    rows = []
    for k, source in enumerate(tags):
        block = [
            dict(model=source, row=n, **onedata(q[i], p[i], n % 10 == 0))
            for n, i in enumerate(range(480 * k, 480 * k + 480))
        ]
        rows += block
        print(
            source,
            [
                np.mean([v[key] for v in block])
                for key in (
                    "fifo",
                    "pj",
                    "latest",
                    "fifo_edges",
                    "proj_edges",
                    "latest_edges",
                )
            ],
            sum(v["fifo"] > v["latest"] + 1e-8 for v in block),
            max(v["lp_gap"] or 0.0 for v in block),
        )
    with open("shift_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for n in [2, 3, 4, 6, 8, 12, 16]:
        block = []
        for j in range(80):
            u = rng.dirichlet(np.ones(n) * 2.0) if j % 3 else np.ones(n) / n
            x = rng.dirichlet(np.ones(n + 1) * 1.25)
            if j % 2:
                x[-1] = 0.0
                x /= x.sum()
            block.append(onedata(u, x[:-1], True, True))
        print("synthetic", n, len(block), max(v["lp_gap"] for v in block))


if __name__ == "__main__":
    run()
