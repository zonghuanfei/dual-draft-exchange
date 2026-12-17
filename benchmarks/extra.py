"""Post-run accounting. Resample complete matched batches with all seeds.
For yield, also report prompt-level paired resampling with seeds averaged.
"""

from pathlib import Path
import json, sys, numpy as np

root = Path(__file__).resolve().parent / "work"
out = root / "results"
read = lambda n: json.loads((out / (n + ".json")).read_text())
src = json.loads((root / "inputs/bench.json").read_text())
config = json.loads((root / "inputs/validation.json").read_text())
src += json.loads((root / "inputs/gsm_tokens.json").read_text())
allgroups = list(dict.fromkeys(t["group"] for t in src))


def save(k, a):
    (out / (k + ".json")).write_text(json.dumps(a, indent=1, allow_nan=False))


def summarize(tag):
    rows = read(tag)
    methods = sorted(set(t["method"] for t in rows))
    seeds = sorted(set(t["seed"] for t in rows))
    ids = sorted(set(i for t in rows for i in t["ix"]))
    batches = sorted(set(t["batch"] for t in rows))
    R = rows[0]["R"]
    L = rows[0]["L"]
    if tag in ("repeat", "newmath"):
        assert ids == (list(range(320, 400)) if tag == "repeat" else list(range(480, 640)))
        assert len(seeds) == 4 and methods == ["gate", "hybrid", "hybrid_raw", "tail", "univer"]
    elif tag == "low":
        old = read("sens_5_3")
        assert len(ids) == 48 and set(ids) == set(i for r in old for i in r["ix"])
        assert len(seeds) == 4 and methods == ["hybrid", "tail", "univer"]
    else:
        assert ids == sorted(config["ids"]) and seeds == sorted(config["seeds"])
        assert methods == sorted(
            config["tests"][tag]["methods"]
            + dict(hold=["gate", "hybrid_raw"], ablate=["tail", "gate"], swap_target=[])[tag]
        )
    assert len(rows) == len(methods) * len(batches) * len(seeds)
    data = np.zeros((len(methods), len(batches), len(seeds), 3))
    seq = np.zeros((len(methods), len(seeds), len(ids), R))
    bucket = {}
    visited = set()
    for t in rows:
        m = methods.index(t["method"])
        s = seeds.index(t["seed"])
        j = t["batch"]
        ix = t["ix"]
        n = len(ix)
        if j not in bucket:
            bucket[j] = ix
        assert bucket[j] == ix and (m, s, j) not in visited
        visited.add((m, s, j))
        assert t["R"] == R and t["n"] == n and t["L"] == L and t["temp"] == rows[0]["temp"]
        v = np.array(t["outputs"])
        h = v[:, :, -2]
        z = v[:, :, -1]
        p = np.array([src[i]["length"] - 1 for i in ix])
        assert np.all((h >= 0) & (h <= L)) and (np.sum(v[:, :, : L + 1] >= 0, 2) == h + 1).all()
        assert np.array_equal(z, p[:, None] + np.arange(R) + h.cumsum(1) - h)
        seq[m, s, [ids.index(i) for i in ix]] = h + 1
        data[m, j, s] = [(h + 1).sum(), t["wall"], t["gpu"]]
    assert (seq >= 1).all() and sum(map(len, bucket.values())) == len(ids)
    results = dict(
        methods={},
        paired={},
        seeds=seeds,
        n=len(ids),
        L=L,
        R=R,
        batches=len(batches),
        T=rows[0]["temp"],
    )
    for i, m in enumerate(methods):
        numbers = data[i].sum(0)
        tokens, wall, gpu = numbers.sum(0)
        tpr = seq[i].mean((1, 2))
        rate = 1000 * numbers[:, 0] / numbers[:, 1]
        assert tokens == seq[i].sum()
        results["methods"][m] = dict(
            tps=1000 * tokens / wall,
            tpr=seq[i].mean(),
            sd_tpr=tpr.std(ddof=1),
            gpu_tps=1000 * tokens / gpu,
            wall_ms=wall,
            tokens=int(tokens),
            tpr_by_seed=tpr.tolist(),
            tps_by_seed=rate.tolist(),
            ms_batch_round=wall / len(seeds) / len(batches) / R,
            by_task={
                g: seq[i][:, [k for k, x in enumerate(ids) if src[x]["group"] == g]].mean()
                for g in allgroups
                if any(src[x]["group"] == g for x in ids)
            },
        )
    for u, v in [
        ("hybrid", "univer"),
        ("tail", "univer"),
        ("tail", "hybrid"),
        ("hybrid", "no_swap_tree"),
        ("hybrid", "hybrid_raw"),
        ("hybrid", "greedy"),
        ("gate", "univer"),
        ("gate", "hybrid"),
        ("hybrid_raw", "univer"),
    ]:
        if u not in methods or v not in methods:
            continue
        i, j = methods.index(u), methods.index(v)
        rng = np.random.default_rng(32911)
        bs = rng.integers(len(batches), size=(16000, len(batches)))
        a = data[i].sum(1)[bs].sum(1)
        b = data[j].sum(1)[bs].sum(1)
        gl = a[:, 0] * b[:, 1] / (b[:, 0] * a[:, 1]) - 1
        mass = seq[[i, j]].sum((1, 3))
        delta = mass[0] - mass[1]
        idx = rng.integers(len(ids), size=(16000, len(ids)))
        gt = mass[0][idx].sum(1) / mass[1][idx].sum(1) - 1
        c, d = [results["methods"][k] for k in [u, v]]
        results["paired"][u + "_" + v] = dict(
            tps=c["tps"] / d["tps"] - 1,
            tpr=c["tpr"] / d["tpr"] - 1,
            range_tps=np.quantile(gl, [0.025, 0.975]).tolist(),
            range_tpr=np.quantile(gt, [0.025, 0.975]).tolist(),
            per_seed_tps=(np.array(c["tps_by_seed"]) / d["tps_by_seed"] - 1).tolist(),
            per_seed_tpr=(np.array(c["tpr_by_seed"]) / d["tpr_by_seed"] - 1).tolist(),
            wins=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
            losses=int((delta < 0).sum()),
        )
    print(
        tag, [(m, round(r["tpr"], 4), round(r["tps"], 3)) for m, r in results["methods"].items()]
    )
    save(tag + "_summary", results)


def ar():
    rs = read("plain")
    spec = read("spec")
    ref = {(r["seed"], r["batch"]): r["ix"] for r in spec}
    assert len(ref) == len(rs) == 177
    for r in rs:
        assert ref.pop((r["seed"], r["batch"])) == r["ix"]
        assert len(r["outputs"]) == r["n"] and all(len(k) == 48 for k in r["outputs"])

    def rate(sub):
        return sum(r["n"] * r["R"] for r in sub) * 1000 / sum(r["wall"] for r in sub)

    data = read("summary")["spec"]["by_method"]
    p = rate(rs)
    res = dict(
        tps=p,
        by_seed=[
            rate([r for r in rs if r["seed"] == s]) for s in sorted(set(r["seed"] for r in rs))
        ],
        tokens=480 * 48 * 3,
        rel={k: v["tps"] / p for k, v in data.items()},
    )
    print("plain", res)
    save("plain_summary", res)


def zero():
    rows = read("deterministic")
    v = [r for t in rows for r in t["rows"]]
    assert len(set(r["prompt"] for r in v)) == len(v) == 48
    n = sum(r["n"] for r in v)
    for r in v:
        assert len(r["tree"]) == len(r["ar"]) == r["n"]
        assert r["tree"][: r["common"]] == r["ar"][: r["common"]]
        assert r["same"] == (r["tree"] == r["ar"])
    res = dict(
        matched=sum(r["same"] for r in v),
        total=len(v),
        prefix_tokens=sum(r["common"] for r in v),
        tokens=n,
        tpr=n / 48 / 12,
        tree_tps=1000 * n / sum(t["tree_ms"] for t in rows),
        ar_tps=1000 * sum(t["ar_tokens"] for t in rows) / sum(t["ar_ms"] for t in rows),
        drift=[[r["prompt"], r["common"], r["n"]] for r in v if not r["same"]],
    )
    print("zero", res)
    save("deterministic_summary", res)


if __name__ == "__main__":
    for tag in sys.argv[1:] or [
        "plain",
        "zero",
        "low",
        "hold",
        "ablate",
        "swap_target",
        "repeat",
        "newmath",
    ]:
        if tag == "plain":
            ar()
        elif tag == "zero":
            zero()
        else:
            summarize(tag)
