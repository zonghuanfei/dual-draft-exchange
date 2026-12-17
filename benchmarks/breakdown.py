"""Descriptive paired comparisons by task. No independence assumption across tokens."""

from pathlib import Path
import numpy as np, json

root = Path(__file__).resolve().parent / "work"
out = root / "results"
read = lambda f: json.loads(f.read_text("utf8"))
rows = read(out / "spec.json")
s = np.load(out / "spec.npy")
inputs = read(root / "inputs/bench.json")
seeds = sorted(set(r["seed"] for r in rows))
X = np.zeros((2, len(seeds), 480, 16))
batch = np.zeros(480)
for r in rows:
    if r["method"] not in ("hybrid", "univer"):
        continue
    m = int(r["method"] == "univer")
    i = seeds.index(r["seed"])
    X[m, i, r["ix"]] = 1 + s[r["offset"] : r["offset"] + r["n"], :, -2]
    batch[r["ix"]] = r["n"]
assert X.min() > 0


def info(ids):
    z = X[:, :, ids, :]
    counts = z.sum(axis=(1, 3))
    v = counts[0] - counts[1]
    rng = np.random.default_rng(157003)
    p = []
    for _ in range(40):
        b = rng.integers(0, len(ids), size=(400, len(ids)))
        p.extend(counts[0][b].sum(1) / counts[1][b].sum(1) - 1.0)
    seed = z.sum((2, 3))
    f = z.reshape(2, len(seeds), len(ids), 4, 4).sum((1, 2, 4))
    return dict(
        n=len(ids),
        tpr=z.mean((1, 2, 3)).tolist(),
        tpr_gain=counts[0].sum() / counts[1].sum() - 1,
        tpr_seed=(seed[0] / seed[1] - 1).tolist(),
        quarters_gain=(f[0] / f[1] - 1).tolist(),
        resample=np.quantile(p, [0.025, 0.975]).tolist(),
        wins=int((v > 0).sum()),
        draw=int((v == 0).sum()),
        losses=int((v < 0).sum()),
    )


Z = {
    g: info([i for i, r in enumerate(inputs) if r["group"] == g])
    for g in dict.fromkeys(i["group"] for i in inputs)
}
Z["all"] = info(list(range(480)))
for g, v in Z.items():
    print(
        g,
        *[round(x * 100, 3) for x in [v["tpr_gain"], *v["resample"]]],
        v["wins"],
        v["draw"],
        v["losses"]
    )
for g, ids in [
    ("small_batch", np.where(batch <= 4)[0]),
    ("medium_batch", np.where((batch >= 5) & (batch <= 15))[0]),
    ("large_batch", np.where(batch >= 16)[0]),
]:
    Z[g] = info(ids.tolist())
    ix = set(ids)
    Y = {}
    for m in ["hybrid", "univer"]:
        sub = [r for r in rows if r["method"] == m and r["ix"][0] in ix]
        assert all(i in ix for r in sub for i in r["ix"])
        Y[m] = (
            1000
            * sum((1 + s[r["offset"] : r["offset"] + r["n"], :, -2]).sum() for r in sub)
            / sum(r["wall"] for r in sub)
        )
    Z[g]["tps"] = Y
    print(g, len(ids), Y)
(out / "breakdown.json").write_text(json.dumps(Z, indent=1, allow_nan=False))
