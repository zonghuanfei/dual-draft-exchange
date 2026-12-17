"""Exhaustive candidate and cut enumeration on small, random instances. No model calls."""

import numpy as np
import json, itertools
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "work"


def route(q, p, u):
    x = p * u
    # Included in an unordered pair under the actual (not counterfactual) distinct-token law.
    mat = np.outer(q, q)
    np.fill_diagonal(mat, 0)
    mat *= 2.0 / mat.sum()
    inc = mat.sum(1)
    hi = (x >= inc) & (inc > 0.0)
    small = ~hi
    low = np.where(small[:, None] & small[None, :], mat, 0.0)
    D = low.sum(1)
    r = np.divide(x, D, where=D > 0, out=np.zeros_like(x))
    if np.any(small & (D <= 0) & (x > 0)) or np.sort(r)[-2:].sum() > 1 - 1e-12:
        return None
    W = np.where(hi[:, None], 1.0 - 0.5 * hi[None, :], np.where(hi[None, :], 0.0, r[:, None]))
    np.fill_diagonal(W, 0)
    mass = (mat * W).sum(1)
    return (2 if hi.any() else 1), mat, W, np.where(hi, np.maximum(x - mass, 0.0), 0.0)


def verify():
    rng = np.random.default_rng(388181)
    check = dict(
        total=0, direct=0, saturated=0, fallback=0, max_target_error=0.0, max_cut_error=0.0
    )
    for n in range(2, 9):
        allsets = np.array(list(itertools.product([0.0, 1.0], repeat=n)))
        for k in range(500):
            q = rng.dirichlet(np.ones(n) * rng.choice([0.5, 1.0, 3.0]))
            p = rng.dirichlet(np.ones(n + 1) * rng.choice([0.35, 1.0, 2.0]))
            if k % 7 == 0:
                p[-1] = 0.0
                p /= p.sum()
            u = [0.0, 0.05, 1.0, rng.random(), rng.random()][k % 5]
            ans = route(q, p[:-1], u)
            check["total"] += 1
            if ans is None:
                check["fallback"] += 1
                continue
            typ, mat, W, rem = ans
            check["direct" if typ == 1 else "saturated"] += 1
            res = np.r_[rem, u * p[-1], 1 - u]
            Y = np.zeros(n + 2)
            hit = 0.0
            for i, j in itertools.combinations(range(n), 2):
                v = W[i, j]
                w = W[j, i]
                other = 1.0 - v - w
                assert min(v, w, other) >= -1e-14
                out = np.zeros(n + 2)
                out[i] = v
                out[j] = w
                if other > 0:
                    assert res.sum() > 0
                    out += other * res / res.sum()
                Y += mat[i, j] * out
                hit += mat[i, j] * (out[i] + out[j])
            err = np.abs(Y - np.r_[u * p, 1.0 - u]).max()
            opt = 1.0 - np.max(
                0.5 * ((allsets @ mat) * allsets).sum(1) - allsets @ (u * p[:-1])
            )
            check["max_target_error"] = max(check["max_target_error"], err)
            check["max_cut_error"] = max(check["max_cut_error"], abs(hit - opt))
    assert check["max_cut_error"] < 1e-11 and check["max_target_error"] < 1e-11
    return check


if __name__ == "__main__":
    r = verify()
    print(r)
    (root / "results/v2").mkdir(parents=True, exist_ok=True)
    (root / "results/v2/cert_check.json").write_text(json.dumps(r, indent=2))
