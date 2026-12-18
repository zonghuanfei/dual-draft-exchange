"""Conditional-expectation estimators for three-layer, nine-parent traces."""

import csv, argparse, sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from dual_draft import PathPlan as Plan
from pair import build_plan


def prefix(q):
    return np.concatenate([np.zeros_like(q[..., :1]), np.cumsum(q[..., :-1], -1)], -1)


def suffix(q):
    return prefix(q[..., ::-1])[..., ::-1]


def condq(q, k):
    if k == 1:
        z = q
    else:
        l = prefix(q)
        r = suffix(q)
        z = q * (l + r if k == 2 else prefix(l * q) + l * r + suffix(r * q))
    return z / z.sum(-1, keepdims=True)


def optimal(q, x, k):
    ix = np.argsort(x / q, axis=-1, kind="stable")
    y = np.take_along_axis(x, ix, axis=-1)
    a = np.take_along_axis(q, ix, axis=-1)
    b = a.copy()
    for j in range(1, k):
        b = a * prefix(b)
    c = b.cumsum(-1)
    c /= c[..., -1:]
    return 1.0 - np.maximum(0.0, np.max(c - y.cumsum(-1), axis=-1))


def peel_value(q, x):
    n = q.shape[-1]
    a = condq(q, 3)
    b = np.maximum(0, x - a)
    reject = np.maximum(0, a - x)
    on = reject.sum(-1)
    y = np.minimum(a, x).sum(-1)
    # After rejecting i, the remaining pair is CPS on all OTHER tokens.
    for i in range(n):
        active = (reject[..., i] > 1e-14) & (b.sum(-1) > 1e-14)
        if not active.any():
            continue
        ix = np.arange(n) != i
        v = optimal(q[active][:, ix], b[active][:, ix] / on[active, None], 2)
        y[active] += reject[active, i] * v
    return y


def policy_value(q, p, u, k, method):
    z = u[..., None] * p
    v = np.minimum(z, q).sum(-1)
    m = k == 3
    if m.any():
        a, b = q[m], z[m]
        v[m] = optimal(a, b, 3) if method == "P" else peel_value(a, b)
    m = k == 2
    if m.any():
        v[m] = optimal(q[m], z[m], 2)
    return v


def policy(q, p, u, ids, m):
    u = float(np.clip(u, 0.0, 1.0))
    k = len(ids)
    p = p.copy()
    if p.sum() > 1.0:
        p /= p.sum()
    initial = np.r_[u * p, u * max(0.0, 1 - p.sum()), 1 - u]
    if u == 0:
        return np.zeros(k), 1.0
    if k >= 2 and m == "P":
        res = Plan(q, initial, k).conditional(ids)
        return res[ids], res[-1]
    rem = q.copy()
    x = initial.copy()
    survival = 1.0
    mass = np.zeros(k)
    for j, i in enumerate(ids):
        if m == "T" and k - j == 2:
            mask = rem > 0.0
            keep = np.where(mask)[0].tolist()
            b, c = [keep.index(t) for t in ids[j:]]
            ref = build_plan(rem[mask], np.r_[x[:-2][mask], x[-2:]]).conditional(b, c)
            mass[j:] = survival * np.asarray([ref[b], ref[c]])
            return mass, survival * ref[-2]
        proposal = condq(rem, k - j)
        h = min(x[i] / proposal[i], 1.0)
        mass[j] = survival * h
        survival *= 1.0 - h
        if survival <= 1e-15:
            return mass, 0.0
        x[:-2] = np.maximum(0.0, x[:-2] - proposal)
        x /= x.sum()
        rem[i] = 0.0
    return mass, survival * x[-1]


def local(row, u, method):
    ids = row[[64, 65, 72]].astype(int)[: int(row[74])]
    return policy(row[:32], row[32:64], u, ids, method)


def get_reach(vals):
    remaining = 1.0
    pairs = []
    for val in vals:
        pairs.append(
            (min(1.0, max(0.0, val / remaining)) if remaining > 0 else 0.0, max(0.0, remaining))
        )
        remaining -= val
    return pairs


def exact(h, method, compare=False):
    n = len(h)
    assert h.shape[1:] == (9, 80) and (h[:, 0, 74] == 3).all()
    u = np.zeros((n, 9))
    w = np.zeros_like(u)
    both = np.zeros((n, 2))
    u[:, 0] = 1
    w[:, 0] = 1
    err = 0.0
    for r, tree in enumerate(h):
        root, zero = local(tree[0], 1.0, method)
        rprev = 1.0
        for node, (x, t) in enumerate(get_reach(root), 1):
            u[r, node] = x
            w[r, node] = t
            sol, skip = local(tree[node], x, method)
            both[r, 1] += rprev * sol.sum()
            start = int(tree[node, 76])
            for child, (a, b) in enumerate(get_reach(sol), start):
                u[r, child] = a
                w[r, child] = rprev * b
            rprev *= skip
        both[r, 0] = 1 - rprev
        if compare:
            for row in tree[:4]:
                a, b = local(row, row[66], method)
                ref = row[[67, 68, 73]][: len(a)]
                err = max(err, abs(ref - a).max(), abs(b - (1 - ref.sum()) * (1.0 - row[69])))
    if compare:
        assert err < 1.0e-7, err
    gain = np.zeros_like(u)
    for j in range(9):
        val = policy_value(h[:, j, :32], h[:, j, 32:64], u[:, j], h[:, j, 74], method)
        gain[:, j] = w[:, j] * val
    y = np.column_stack([gain[:, 0], gain[:, 1:4].sum(1), gain[:, 4:].sum(1)])
    raw = np.column_stack([both, y[:, 2]])
    return y, raw, err


def intervals(obj, ids):
    # G[:,j]/G[j,j] along each side, then the two mixed differences.
    rank = obj.rank[ids]
    j = rank.max()
    L = np.r_[np.cumprod(obj.left[:j][::-1])[::-1], 1.0]
    R = np.r_[1.0, np.cumprod(obj.right[j:])]
    a = np.maximum(0.0, np.diff(L, prepend=0.0))
    b = np.maximum(0.0, -np.diff(R, append=0.0))
    left, right = np.nonzero((a > 0)[:, None] & (b > 0)[None, :])
    Q = np.r_[0.0, obj.q.cumsum()]
    # Dot product instead of differencing near tiny endpoint masses.
    total = Q[right + j + 1] - Q[left]
    for i in np.where(total < 1e-9)[0]:
        total[i] = obj.q[left[i] : j + 1 + right[i]].sum()
    weights = a[left] * b[right] * total / (obj.L[j] + obj.R[j] - obj.q[j])
    chosen = rank[None, :] >= left[:, None]
    missing = np.maximum(0.0, total - (chosen * obj.q[rank]).sum(-1))
    win = chosen * (obj.q[rank] + (missing / chosen.sum(-1))[:, None]) / total[:, None]
    win = win / win.sum(1, keepdims=True)
    assert abs(weights.sum() - 1) < 1e-8
    weights = weights / weights.sum()
    x = win * obj.keep[rank]
    y = x + np.maximum(0.0, 1 - x.sum(-1))[:, None] * obj.residual[ids]
    return weights, y


def evaluate(children, X):
    result = 0.0
    left = np.ones(len(X))
    for j, row in enumerate(children):
        p = row[32:64]
        q = row[:32]
        k = int(row[74])
        ids = np.argsort(p / q, kind="stable")
        q = q[ids]
        p = p[ids]
        b = q.copy()
        for _ in range(1, k):
            b = q * prefix(b)
        cov = b.cumsum()
        cov /= cov[-1]
        # H=m-max(0,max_k m*F_k-x*P_k). Avoid division when m is zero.
        penalty = (left[:, None] * cov - X[:, j, None] * p.cumsum()).max(-1)
        result += left - np.maximum(0.0, penalty)
        left = np.maximum(0.0, left - X[:, j])
    return result


def triple(row, u):
    p = row[32:64] * u
    ids = row[[64, 65, 72]].astype(int)
    plan = Plan(row[:32], np.r_[p, max(0.0, 1 - p.sum())], 3)
    a, Y = intervals(plan, ids)
    # Separate virtual rejection from the combined outside slot.
    virtual = 0.0 if u == 1.0 or plan.miss == 0 else min(1.0, (1.0 - u) / plan.miss)
    return a, Y, virtual


def lower(tree, node, u, det_average):
    row = tree[node]
    start = int(row[76])
    if u <= 0:
        return 0.0, 1.0
    if int(row[74]) == 3:
        a, Y, virtual = triple(row, u)
        avg = a @ Y
        reject = max(0.0, 1.0 - avg.sum()) * virtual
        if det_average:
            value = evaluate(tree[start : start + 3], avg[None, :])[0]
        else:
            value = a @ evaluate(tree[start : start + 3], Y)
        return value, reject
    q = row[:32]
    x = u * row[32:64]
    i = int(row[64])
    p = min(1.0, x[i] / q[i])
    reject = (1.0 - p) * (1.0 - u) / max(1.0e-30, np.maximum(x - q, 0).sum() + 1.0 - x.sum())
    y = tree[start]
    v = optimal(y[:32], p * y[32:64], int(y[74]))
    return v, reject


def value(tree, average):
    w, Y, _ = triple(tree[0], 1.0)
    if average:
        Y = (w @ Y)[None, :]
        w = np.ones(1)
    first = evaluate(tree[1:4], Y)
    last = []
    cache = {}
    for branch in Y:
        attempt = 1.0
        total = 0.0
        for i, (u, _) in enumerate(get_reach(branch), 1):
            if attempt <= 0:
                break
            key = (i, u)
            if key not in cache:
                cache[key] = lower(tree, i, u, average)
            inc, r = cache[key]
            total += attempt * inc
            attempt *= r
        last.append(total)
    return [float(w @ first), float(w @ last)]


def contrast(history, source, with_interval):
    n, steps = history.shape[:2]
    batch = history.reshape(-1, 9, 80)
    p, _, _ = exact(batch, "P")
    t, _, _ = exact(batch, "T")
    x = 1 + p.sum(1)
    outputs = {"joint_vs_split": 1 + t.sum(1)}
    if with_interval:
        outputs["integrated_vs_draw"] = (
            1 + p[:, 0] + np.array([sum(value(row, False)) for row in batch])
        )
    for key, y in outputs.items():
        yield key, x.reshape(n, steps).mean(1), y.reshape(n, steps).mean(1)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("captures", type=Path, help="Trace folder written by replay.py --capture")
    folder = arg.parse_args().captures
    rows = []
    for setting, n in [("split16", 96), ("split15", 72)]:
        for name, h in [("PI", "P"), ("Split", "T")]:
            files = sorted((folder / setting).glob(f"{setting}-{name}-*.npz"))
            if not files:
                raise FileNotFoundError(f"No {setting} {name} traces")
            chunks = [np.load(f, allow_pickle=False)["hist"] for f in files]
            ar = np.concatenate(chunks)
            if ar.shape != (n, 32, 9, 80):
                raise ValueError("Both seeds and all batches are required")
            for key, t, c in contrast(ar, h, n == 96 or h == "P"):
                rows.extend([n, h, key, i, 32, x, y] for i, (x, y) in enumerate(zip(t, c)))
                print(setting, name, key, float(t.mean()), float(c.mean()), flush=True)
    with (folder / "frozen.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow("cohort history control row rounds test_yield control_yield".split())
        w.writerows(rows)


if __name__ == "__main__":
    main()
