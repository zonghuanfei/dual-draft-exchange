"""Repeated domains: equal-weight prompt means across old and new seeds.
No pooled TPS across protocols. A row is one prompt, independent of the number of retests.
"""

from pathlib import Path
import numpy as np, json

d = Path(__file__).resolve().parent / "work"
out = d / "results"
read = lambda k: json.loads((out / (k + ".json")).read_text())
methods = ["hybrid", "univer", "gate", "tail", "hybrid_raw"]


def arrays(tag):
    rows = read(tag)
    if tag in ["spec", "sens_5_3"]:
        s = np.load(out / (tag + ".npy"))
    z = {}
    for r in rows:
        if r["method"] not in methods:
            continue
        v = np.array(r["outputs"]) if "outputs" in r else s[r["offset"] : r["offset"] + r["n"]]
        tau = (v[:, :, -2] + 1).mean(1)
        for i, t in zip(r["ix"], tau):
            if tag == "spec" and i // 80 != 4:
                continue
            h = z.setdefault(i, {}).setdefault(r["method"], {})
            assert r["seed"] not in h
            h[r["seed"]] = t
    return z


def combined(tags, test, baseline):
    seen = {}
    for tag in tags:
        for i, r in arrays(tag).items():
            if test not in r or baseline not in r:
                continue
            v = seen.setdefault(i, {})
            assert sorted(r[test]) == sorted(r[baseline])
            for seed in r[test]:
                assert seed not in v
                v[seed] = [r[test][seed], r[baseline][seed]]
    assert len(seen) > 0
    x = np.array([np.mean(list(v.values()), 0) for v in seen.values()])
    rng = np.random.default_rng(9891)
    g = []
    for j in range(80):
        ix = rng.integers(len(x), size=(200, len(x)))
        v = x[ix].sum(1)
        g.extend(v[:, 0] / v[:, 1] - 1)
    return dict(
        n=len(x),
        seeds=sorted(set(len(v) for v in seen.values())),
        methods=[test, baseline],
        tpr=x.mean(0).tolist(),
        gain=x[:, 0].sum() / x[:, 1].sum() - 1,
        quantiles=np.quantile(g, [0.025, 0.975]).tolist(),
        wins=int((x[:, 0] > x[:, 1]).sum()),
        losses=int((x[:, 0] < x[:, 1]).sum()),
    )


def main():
    z = {}
    for group, initial, repeat, added in [
        ("math", "spec", "repeat", "newmath"),
        ("low", "sens_5_3", "low", "hold"),
    ]:
        z[group] = {}
        for label, tags in [
            ("same", [initial, repeat]),
            ("new", [added]),
            ("all", [initial, repeat, added]),
        ]:
            tmp = {}
            for a, b in [
                ("hybrid", "univer"),
                ("tail", "univer"),
                ("tail", "hybrid"),
                ("gate", "univer"),
                ("hybrid_raw", "univer"),
            ]:
                if group == "low" and label == "same" and a in ["gate", "hybrid_raw"]:
                    continue
                v = combined(tags, a, b)
                tmp[a + "_" + b] = v
                if a == "hybrid":
                    print(group, label, v)
            z[group][label] = tmp
    (out / "replication.json").write_text(json.dumps(z, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
