from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import *
from exact import batch
import time, statistics, csv, random

random.seed(97921)
rng = np.random.default_rng(511391)


def measure(q, p, a, b, key, rounds):
    refs = [batch(q, p, a, b, k) for k in range(3)]
    err = max(np.max(abs(r[:, 0] - refs[0][:, 0])) for r in refs)
    print(key, "error", err, "n", len(q), flush=True)
    assert err < 1e-8
    rows = []
    names = ["exchange", "projection_jm", "contracted_flow"]
    methods = [0, 1, 2]
    for j in range(rounds):
        if j % 2 == 0:
            random.shuffle(methods)
        else:
            methods = methods[::-1]
        ix = rng.permutation(len(q))
        args = q[ix], p[ix], a[ix], b[ix]
        for i, m in enumerate(methods):
            t = time.perf_counter_ns()
            v = batch(*args, m)
            elapsed = (time.perf_counter_ns() - t) / (1000 * len(q))
            assert np.array_equal(v, refs[m][ix])
            rows.append([key, j, i, names[m], len(q), elapsed])
    print(
        {
            n: round(statistics.median(x[-1] for x in rows if x[3] == n), 4)
            for n in names
        },
        flush=True,
    )
    return rows


def pair_indices(q):
    a = []
    b = []
    for r in q:
        j = r * (1 - r)
        k = rng.choice(len(r), p=j / j.sum())
        t = r.copy()
        t[k] = 0
        h = rng.choice(len(t), p=t / t.sum())
        a.append(k)
        b.append(h)
    return np.array(a), np.array(b)


if __name__ == "__main__":
    q, p = map(np.vstack, zip(*(compare(k) for k in tags)))
    data = measure(q, p, *pair_indices(q), "frozen32", 20)
    for n in [8, 16, 32, 64, 128]:
        m = {8: 1024, 16: 1024, 32: 512, 64: 256, 128: 96}[n]
        q = rng.dirichlet(np.ones(n), size=m)
        p = rng.dirichlet(np.ones(n + 1), size=m)[:, :n].copy()
        data += measure(q, p, *pair_indices(q), f"synthetic{n}", 10)
    with open("cpu_times.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["set", "round", "position", "implementation", "nodes", "us_per_node"]
        )
        w.writerows(data)
