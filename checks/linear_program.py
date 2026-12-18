"""Independent enumeration of all k-subsets, all Hall cuts and a direct primal LP.
Does not use the solver's sampling code, PAV, forest formula or prefix theorem as oracle."""

import itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dual_draft import PathPlan as Plan


def enumerate_case(q, p, k, check_lp=False):
    n = len(q)
    S = np.array(list(itertools.combinations(range(n), k)), int)
    prob = q[S].prod(1)
    prob /= prob.sum()
    cuts = np.arange(2**n)[:, None] >> np.arange(n) & 1
    # Sum probabilities of all proposal sets contained in each subset.
    f = (cuts[:, S].min(2) * prob).sum(1)
    opt = 1.0 - (f - cuts @ p[:n]).max()
    plan = Plan(q, p, k)
    rows = np.array([plan.conditional(s) for s in S])
    assert np.isfinite(rows).all() and rows.min() >= -1e-13
    hit = np.sum(prob * rows[np.arange(len(S))[:, None], S].sum(1))
    err = dict(
        row=float(np.max(abs(rows.sum(1) - 1))),
        target=float(np.max(abs(prob @ rows - p))),
        cut=float(abs(hit - opt)),
        reported=float(abs(plan.optimal - opt)),
        lp=0.0,
    )
    if check_lp:
        # Variables P(draft set S, target token j) for *every* row and column.
        m = len(S)
        t = len(p)
        ix = np.arange(m * t)
        obj = np.zeros((m, t))
        obj[np.arange(m)[:, None], S] = -1
        C = coo_matrix(
            (np.ones(2 * m * t), (np.r_[ix // t, m + ix % t], np.tile(ix, 2))),
            shape=(m + t, m * t),
        )
        ans = linprog(
            obj.ravel(),
            A_eq=C,
            b_eq=np.r_[prob, p],
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        assert ans.success, ans.message
        err["lp"] = float(abs(hit + ans.fun))
    if max(err.values()) > 2e-9:
        raise AssertionError((n, k, q, p, err))
    return err, len(S)


def main():
    rng = np.random.default_rng(20261218)
    logs = {}
    for n in range(2, 10):
        for k in range(1, n + 1):
            r = logs.setdefault(k, dict(cases=0, sets=0, lps=0))
            for i in range(20):
                q = rng.dirichlet(np.full(n, (0.5, 1.0, 3.0)[i % 3]))
                p = rng.dirichlet(np.full(n + 2, (0.4, 1.0, 2.0)[i % 3]))
                if i % 2 == 0:
                    p[-2:] = 0
                if i % 5 == 1:
                    p[: n // 2] = 0
                if i == 0:
                    q[:] = 1 / n
                    p[:n] = 1 / n
                if i == 2:
                    p[:n] = q
                if i == 3:
                    p[:n] = 0
                if i == 4:
                    p[:n] = 0
                    p[0] = 1
                if i == 5:
                    q[:] = 0.0001 / (n - 1)
                    q[0] = 0.9999
                if i == 6:
                    p[:n] = q * rng.integers(1, 4, n)
                if i == 7:
                    p[:n] = 0.1 * q
                p /= p.sum()
                lp = i in (8, 11, 16) and n <= 8
                err, size = enumerate_case(q, p, k, lp)
                r["cases"] += 1
                r["sets"] += size
                r["lps"] += int(lp)
                for a, b in err.items():
                    r[a] = max(r.get(a, 0), b)
    assert max(u["lp"] for u in logs.values()) < 1e-10
    print("Max LP error", max(u["lp"] for u in logs.values()))
    assert sum(u["lps"] for u in logs.values()) == 105
    print("105 independent linear programs checked")


if __name__ == "__main__":
    main()
