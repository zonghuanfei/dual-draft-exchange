"""Summarize complete batches. One sample for tau is one prompt x seed x round.
TPS divides the total number actually emitted by accumulated synchronized wall time.
Bootstrap complete paired batches, keeping all their seeds together."""

from pathlib import Path
import numpy as np, json, csv, sys

d = Path(__file__).resolve().parent / "work"
out = d / "results"
load = lambda f: json.loads(f.read_text("utf8"))
src = load(d / "inputs/bench.json")
domains = ["MT", "Translation", "Summary", "QA", "Math", "RAG"]


def summarize(tag):
    rows = load(out / (tag + ".json"))
    s = np.load(out / (tag + ".npy"))
    L = rows[0]["L"]
    R = rows[0]["R"]
    seeds = sorted({t["seed"] for t in rows})
    n = len(seeds)
    arms = sorted({t["method"] for t in rows})
    ids = sorted(set(i for r in rows for i in r["ix"]))
    batches = sorted(set(r["batch"] for r in rows))
    assert len(s) == len(ids) * len(arms) * n
    assert len(ids) == (480 if tag == "spec" else 48)
    assert n == (3 if tag == "spec" else 1)
    seen = set()
    lengths = np.zeros((len(arms), n, len(src), R), dtype=np.int32)
    num = np.zeros((len(arms), n, len(batches), 4))
    assignment = {}
    for row in rows:
        ix = row["ix"]
        k = row["offset"]
        m = arms.index(row["method"])
        si = seeds.index(row["seed"])
        j = row["batch"]
        z = s[k : k + len(ix)]
        assert k == len(seen)
        if j not in assignment:
            assignment[j] = ix
        assert assignment[j] == ix
        assert (
            row["R"] == R
            and row["L"] == L
            and row["temp"] == rows[0]["temp"]
            and row["n"] == len(ix)
        )
        for i in ix:
            assert (m, si, i) not in seen
            seen.add((m, si, i))
        h = z[:, :, -2]
        assert np.min(h) >= 0 and np.max(h) <= L
        assert (np.sum(z[:, :, : L + 1] >= 0, 2) == h + 1).all()
        assert np.all(z[:, :, 0] >= 0)
        a = z[:, :, -1]
        p = np.array([src[i]["length"] - 1 for i in ix])
        assert np.array_equal(a, p[:, None] + np.arange(R) + h.cumsum(1) - h)
        lengths[m, si, ix, :] = h + 1
        num[m, si, j] = [(h + 1).sum(), row["wall"], row["gpu"], len(ix) * R]
    assert len(seen) == len(s) and np.min(lengths[:, :, ids, :]) > 0
    r = dict(
        n=len(ids),
        L=L,
        R=R,
        temperature=rows[0]["temp"],
        seeds=seeds,
        batches=len(batches),
        batch_range=[min(map(len, assignment.values())), max(map(len, assignment.values()))],
        by_method={},
        compare={},
    )
    rng = np.random.default_rng(183)
    bs = rng.integers(len(batches), size=(16000, len(batches)))
    for m, name in enumerate(arms):
        v = num[m].sum(1)
        z = v.sum(0)
        tau = v[:, 0] / v[:, 3]
        tps = 1000 * v[:, 0] / v[:, 1]
        x = lengths[m][:, ids, :]
        d0 = dict(
            tokens=int(z[0]),
            rounds=int(z[3]),
            wall_ms=float(z[1]),
            tpr=z[0] / z[3],
            tps=1000 * z[0] / z[1],
            gpu_tps=1000 * z[0] / z[2],
            mean_seed_tps=tps.mean(),
            sd_seed_tpr=tau.std(ddof=1) if n > 1 else None,
            sd_seed_tps=tps.std(ddof=1) if n > 1 else None,
            tpr_by_seed=tau.tolist(),
            tps_by_seed=tps.tolist(),
            complete=(x == L + 1).mean(),
            depth=[(x > i).mean() for i in range(1, L + 1)],
        )
        d0["task"] = {}
        for g in domains:
            group = [i for i in ids if src[i]["group"] == g]
            assert len(group) == len(ids) // 6
            p = lengths[m][:, group].mean((1, 2))
            d0["task"][g] = dict(
                tpr=p.mean(), sd=p.std(ddof=1) if n > 1 else None, per_seed=p.tolist()
            )
        r["by_method"][name] = d0
    for a, b in [
        ("ours", "univer"),
        ("hybrid", "univer"),
        ("hybrid", "ours"),
        ("hybrid", "greedy"),
        ("univer", "greedy"),
        ("ours", "greedy"),
        ("ours", "traversal"),
        ("hybrid", "rrsw"),
        ("ours", "no_swap"),
        ("hybrid", "no_swap_tree"),
        ("ours", "ours_raw"),
        ("hybrid", "hybrid_raw"),
    ]:
        if a not in arms or b not in arms:
            continue
        i, j = arms.index(a), arms.index(b)
        a1 = num[i].sum(0)
        b1 = num[j].sum(0)
        A = a1[bs].sum(1)
        B = b1[bs].sum(1)
        gain = A[:, 0] * B[:, 1] / (B[:, 0] * A[:, 1]) - 1
        length = A[:, 0] / B[:, 0] - 1
        ao = r["by_method"][a]
        bo = r["by_method"][b]
        wins = lengths[i][:, ids].sum((0, 2)) - lengths[j][:, ids].sum((0, 2))
        r["compare"][a + "_" + b] = dict(
            tps=ao["tps"] / bo["tps"] - 1,
            tpr=ao["tpr"] / bo["tpr"] - 1,
            tps_range=np.quantile(gain, [0.025, 0.975]).tolist(),
            tpr_range=np.quantile(length, [0.025, 0.975]).tolist(),
            prompt_volume_wins=int((wins > 0).sum()),
            draw=int((wins == 0).sum()),
            task_tpr={g: ao["task"][g]["tpr"] / bo["task"][g]["tpr"] - 1 for g in domains},
            seed_tps=(np.asarray(ao["tps_by_seed"]) / bo["tps_by_seed"] - 1.0).tolist(),
        )
    print(tag, [(k, round(v["tps"], 2), round(v["tpr"], 4)) for k, v in r["by_method"].items()])
    print("hybrid/univer", r["compare"]["hybrid_univer"]["tps"])
    return r


if __name__ == "__main__":
    tags = sys.argv[1:] or [
        "spec",
        "sens_2_10",
        "sens_3_10",
        "sens_4_10",
        "sens_5_10",
        "sens_5_6",
        "sens_5_3",
    ]
    results = {t: summarize(t) for t in tags}
    (out / "summary.json").write_text(json.dumps(results, indent=1, allow_nan=False))
    with (out / "table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run",
                "method",
                "depth",
                "temperature",
                "rounds",
                "tokens",
                "tokens_per_sec",
                "tokens_per_round",
                "sd_seed_tpr",
                "wall_ms",
                *domains,
            ]
        )
        for t, r in results.items():
            for k, v in r["by_method"].items():
                w.writerow(
                    [
                        t,
                        k,
                        r["L"],
                        r["temperature"],
                        v["rounds"],
                        v["tokens"],
                        v["tps"],
                        v["tpr"],
                        v["sd_seed_tpr"],
                        v["wall_ms"],
                        *[v["task"][g]["tpr"] for g in domains],
                    ]
                )
