"""Independent implementation of per-node equations and postorder verification.
Draws outside draft top-32 are checked as one outcome. Network weights not required.
"""

import sys, json, numpy as np
from pathlib import Path

out = Path(__file__).resolve().parent / "work" / "results"


def vexchange(q, p, u, a, b, raw=False):
    # Build dense kernels on CPU, using the equivalent virtual IID target.
    n, V = q.shape
    I = np.arange(n)
    i = I[:, None]
    j = np.arange(V)[None, :]

    def warp(x):
        for k in (16, 8, 4, 2, 1):
            x = x + x[:, np.arange(32) ^ k]
        return x[:, 0]

    comp = 1.0 - q
    if V == 32:
        tail = q.copy()
        tail[:, 0] = 0.0
        comp[:, 0] = warp(tail)
        Z = warp(q * comp)
    else:
        Z = 1.0 - (q**2).sum(1)
    assert np.max(abs(1.0 - (q**2).sum(1) - Z)) < 1e-14
    # Retain the GPU order of multiply, divide, then add to break ULP-level ties.
    virtual = u[:, None] * p * Z[:, None]
    ix = np.argsort(virtual / q + q, axis=1, kind="stable")
    inv = np.argsort(ix, axis=1)
    x = q[i, ix]
    target = p[i, ix] * u[:, None] * Z[:, None]
    before = np.c_[np.zeros(n), x[:, :-1].cumsum(1)]
    h = 2 * before + x
    diff = 2 * x * before - target
    rem = diff.copy()
    M = np.zeros((n, V, V))
    # Match local incoming/outgoing quantities directly. At low temperature, subtracting
    # nearly equal cumulative masses can leave a spurious edge between tiny atoms.
    for row in range(n):
        queue = []
        head = 0
        M[row, j[0], j[0]] = x[row]
        if raw:
            continue
        for k in range(V):
            if rem[row, k] < 0:
                queue.append(k)
            while head < len(queue) and rem[row, k] > 0:
                f = queue[head]
                value = min(-rem[row, f], rem[row, k])
                delta = x[row, f] + x[row, k] + 2.0 * x[row, f + 1 : k].sum()
                swap = value / delta
                M[row, f, k] += swap
                M[row, k, f] += swap
                M[row, k, k] -= swap
                M[row, f, f] -= swap
                rem[row, k] -= value
                rem[row, f] += value
                if rem[row, f] >= 0:
                    head += 1
    assert (
        M.min() > -2.0e-10
        and np.max(abs((M * h[:, None, :]).sum(2) - target - x**2 - rem)) < 1e-9
    )
    A = inv[I, a]
    B = inv[I, b]
    ka = M[I, A] / x[I, A, None]
    kb = M[I, B] / x[I, B, None]
    win = (ka * kb.cumsum(1)).sum(1)
    keep = np.divide(target, target + rem.clip(0), out=np.ones_like(target), where=rem > 0)
    pa = win * keep[I, A]
    pb = (1 - win) * keep[I, B]
    res = (-rem[i, inv]).clip(0) / Z[:, None]
    if raw:
        z = res.sum(1) + u * (1.0 - p.sum(1)).clip(0) + 1.0 - u
        g = (1.0 - pa - pb).clip(0) / np.maximum(1.0e-100, z)
        pa += g * res[I, a]
        pb += g * res[I, b]
        res[I, a] = 0
        res[I, b] = 0.0
    return pa, pb, res


def compute(q, p, u, a, b, m):
    x = p * u[:, None]
    n = len(q)
    I = np.arange(n)
    if m in ("greedy", "univer"):
        r = q.copy()
        r[:, 0] = 0.0
        r /= r.sum(1, keepdims=True)
        pb = np.minimum(1.0, x[I, b] / r[I, b])
        candidate = (x - r).clip(0.0)
        pa = candidate[:, 0] * (1.0 - pb) / np.maximum(1.0 - np.minimum(x, r).sum(1), 1.0e-16)
        candidate[:, 0] = 0.0
        return pa, pb, candidate
    if m in ("traversal", "rrsw"):
        pa = np.minimum(1.0, x[I, a] / q[I, a])
        mass = 1 - np.minimum(x, q).sum(1)
        remainder = (x - q).clip(0.0)
        second = q.copy()
        second[I, a] = 0.0
        second /= second.sum(1, keepdims=True)
        pb = (1 - pa) * np.minimum(
            1.0, remainder[I, b] / np.maximum(1.0e-200, mass * second[I, b])
        )
        return pa, pb, (remainder - mass[:, None] * second).clip(0.0)
    return vexchange(q, p, u, a, b, m in ("no_swap", "no_swap_tree"))


def check(tag):
    meta = json.loads((out / (tag + ".json")).read_text())
    z = np.load(out / (tag + ".npz"))
    h = z["hist"]
    stream = z["streams"]
    data = {}
    for info, log, tokens in zip(meta, h, stream):
        m = info["m"]
        R, N = log.shape[:2]
        L = int(np.log2(N + 1))
        # Check every sibling position including inactive subtrees.
        vert = m in [
            "univer",
            "traversal",
            "hybrid",
            "hybrid_raw",
            "no_swap_tree",
            "tail",
            "gate",
        ]
        arr = log.reshape(-1, 80)
        n = len(arr)
        q, p = arr[:, :32], arr[:, 32:64]
        a, b = arr[:, 64].astype(int), arr[:, 65].astype(int)
        noise = np.random.default_rng(info["seed"]).random((96, 256))[:R]

        def pick(q, r):
            s = q.cumsum(1)
            return (s <= r[:, None] * s[:, [-1]]).sum(1)

        fixed = m in ("greedy", "univer")
        first = q if m in ("traversal", "rrsw") else q * (1 - q)
        pred = pick(first, noise[:, 1 : 2 * N + 1 : 2].ravel())
        if m == "gate":
            full = arr[:, 72] >= 0.5
            assert np.allclose(q[full, 0], arr[full, 72])
            pred[full] = 0
        assert np.all(a == 0) if fixed else np.array_equal(a, pred)
        tail = q.copy()
        tail[np.arange(n), a] = 0.0
        assert np.array_equal(b, pick(tail, noise[:, 2 : 2 * N + 1 : 2].ravel()))
        assert np.all(a != b) and np.isfinite(arr).all()
        u = arr[:, 66]
        assert (log[:, 0, 66] == 1.0).all()
        if m == "gate":
            pa = np.zeros(n)
            pb = pa.copy()
            res = np.zeros_like(q)
            for mask, style in ((full, "univer"), (~full, "hybrid")):
                if mask.any():
                    pa[mask], pb[mask], res[mask] = compute(
                        q[mask], p[mask], u[mask], a[mask], b[mask], style
                    )
        else:
            pa, pb, res = compute(q, p, u, a, b, m)
        Rmass = res.sum(1) + u * (1.0 - p.sum(1)).clip(0)
        err = np.stack(
            (abs(pa - arr[:, 67]), abs(pb - arr[:, 68]), abs(Rmass - arr[:, 70]))
        ).max()
        assert err < 5.0e-7, (m, info["index"], err)
        prob = Rmass / np.maximum(1.0 - u + Rmass, 1e-20)
        prob[u == 1.0] = 1.0
        viable = (1.0 - pa - pb > 1e-7) & (1.0 - u + Rmass > 1.0e-7)
        assert np.max(abs(prob - arr[:, 69])[viable], initial=0) < 5.0e-7
        if vert:
            left = pa
            right = np.clip(pb / np.maximum(1.0 - pa, 1.0e-18), 0.0, 1.0)
            assert np.max(abs(left - arr[:, 77])) < 5.0e-7
            assert np.max(abs(right - arr[:, 78])[1.0 - pa > 1.0e-6], initial=0.0) < 1e-6
        else:
            toss = noise[:, 64 : 64 + N].ravel()
            assert np.array_equal(toss < pa, arr[:, 77] > 0)
            assert np.array_equal((toss >= pa) & (toss < pa + pb), arr[:, 78] > 0)
        child = np.column_stack((arr[:, 77], arr[:, 78])).reshape(R, 2 * N)
        assert np.array_equal(child[:, : N - 1], log[:, 1:, 66])
        order = []

        def post(t):
            if t < N:
                post(2 * t + 1)
                post(2 * t + 2)
            order.append(t)

        post(0)
        for r, record in enumerate(tokens):
            for j in order:
                if j >= N:
                    ok = noise[r, 64 + j] < child[r, j - 1]
                elif vert:
                    ok = noise[r, 64 + j] < log[r, j, 69]
                else:
                    ok = log[r, j, 66] > 0 and not log[r, j, 77:79].any()
                if ok:
                    break
            assert j == int(log[r, 0, 79]), (j, log[r, 0, 79])
            k = j
            path = []
            while k:
                idx = (k - 1) // 2
                path.append(int(log[r, idx, 73 + (k - 1) % 2]))
                k = idx
            assert np.array_equal(record[: len(path)], path[::-1]) and record[-2] == len(path)
            if j < N:
                i = r * N + j
                y = (res[i].cumsum() <= noise[r, 128 + j] * Rmass[i]).sum()
                assert y == int(arr[i, 71]) and record[len(path)] == arr[i, 75], (
                    m,
                    r,
                    y,
                    arr[i, 71],
                )
        assert info["nt"] == int(R + tokens[:, -2].sum())
        d = data.setdefault(m, dict(nodes=0, rounds=0, max_error=0.0))
        d["nodes"] += n
        d["rounds"] += R
        d["max_error"] = max(d["max_error"], float(err))
    print(tag, data)
    (out / (tag + ".check.json")).write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        check(tag)
