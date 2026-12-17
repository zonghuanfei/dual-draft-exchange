"""Recompute the paired, exact-solver and terminal-only comparisons using only the standard library."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from math import isclose
import sys

folder = Path(__file__).resolve().parent / "v3"


def rows(name):
    with open(folder / name, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((folder / name).read_text("utf8"))


def check(a, b):
    assert isclose(a, b, abs_tol=1e-8, rel_tol=1e-9), (a, b)


def repeat(prefix):
    def key(e):
        return e["batch"], e["seed"]

    def stats(x):
        s = lambda name: sum(float(t[name]) for t in x)
        u = s("u_tokens")
        h = s("h_tokens")
        return [
            h / u - 1,
            s("h_ms") / s("u_ms") - 1,
            h * s("u_ms") / (u * s("h_ms")) - 1,
        ], [u * 1000 / s("u_ms"), h * 1000 / s("h_ms")]

    a = rows(prefix + "_old_pairs.csv")
    b = rows(prefix + "_all4_pairs.csv")
    r = [e for e in b if e["seed"] != "1640831"]
    fresh = [e for e in b if e["seed"] == "1640831"]
    assert len(a) == len(r) == len(fresh) * 3
    byid = {key(e): e for e in a}
    for e in r:
        assert all(byid[key(e)][k] == e[k] for k in ["n", "u_tokens", "h_tokens"])
    for batch in set(e["batch"] for e in b):
        sub = [e for e in b if e["batch"] == batch]
        assert len(sub) == 4 and sum(int(e["univer_first"]) for e in sub) == 2
    for n, z in [("old", a), ("retest", r), ("newseed", fresh), ("all4", b)]:
        e, t = stats(z)
        assert sum(int(v["n"]) for v in z) == 480 * len(set(v["seed"] for v in z))
        ref = read(prefix + "_" + n + "_summary.json")
        for i, v in enumerate(e):
            check(v * 100, ref["mean"][i])
        for i, v in enumerate(t):
            check(v, ref["tps"][i])
        print(
            f"{prefix} {n:9s} yield {e[0]:+.3%}  wall {e[1]:+.3%}  TPS {t[0]:.2f} -> {t[1]:.2f} ({e[2]:+.3%})"
        )


def terminal(prefix):
    rec = read(prefix + "_both.json")
    raw = rows(prefix + "_walk.csv")
    assert len(raw) == 2 * 36 * 3 * 12
    groups = defaultdict(list)
    for t in raw:
        groups[t["method"], int(t["pass"]), t["batch"], t["seed_index"]].append(
            float(t["ms"]) * 1000
        )
    assert len(groups) == 216 and all(len(x) == 12 for x in groups.values())
    timed = rows(prefix + "_terminal.csv")
    dates = sorted({x["seed"] for x in timed})
    for k in ["prune", "last_ratio", "last"]:
        subset = [x for x in timed if x["method"] == k]
        assert len(subset) == 72
        for e in subset:
            check(
                median(
                    groups[
                        k,
                        int(e["timing_pass"]),
                        e["batch"],
                        str(dates.index(e["seed"])),
                    ]
                ),
                float(e["locked_us"]),
            )
        score = mean(float(t["locked_us"]) for t in subset)
        wall = (
            1000
            * sum(int(t["tokens"]) for t in subset)
            / sum(float(t["wall_ms"]) for t in subset)
        )
        check(score, rec["timings"][k]["locked_us"])
        check(wall, rec["timings"][k]["pooled"])
        print(
            f"{prefix} {k:10s} replay {score:.3f} us/batch, aggregate {wall:.2f} tokens/s"
        )
    c = rec["common"]
    assert c["eligible"] == c["direct"] + c["saturated"] + c["fallback"]
    assert c["err"] < 1e-8
    print(
        f"{prefix} frozen last level, simple {c['direct']}/{c['eligible']}, full {c['direct']+c['saturated']}/{c['eligible']}"
    )


def exact():
    a = rows("solver_checks.csv")
    b = rows("shift_checks.csv")
    assert len(a) == len(b) == 1920
    assert max(float(r["spread"]) for r in a) < 1e-12
    assert max(float(r["max_margin"]) for r in a) < 1e-12
    for m in ["smol", "small_big", "small_four", "big_four"]:
        x = [t for t in a if t["model"] == m]
        assert len(x) == 480
        avg = lambda field: mean(float(t[field]) for t in x)
        print(
            f"{m:12s} optimum {avg('accept'):.4%} projected {avg('projected_edges'):.2f} direct {avg('edges'):.2f} TV {avg('branch_tv'):.5f}"
        )
    print(
        "Fewer edges {0:.3%}".format(
            1
            - sum(int(e["edges"]) for e in a)
            / sum(int(e["projected_edges"]) for e in a)
        )
    )
    assert (
        sum(bool(t["lp_gap"]) for t in b) == 192
        and max(float(t["lp_gap"] or 0) for t in b) < 1e-8
    )
    print(
        "Rank change",
        [(k, round(mean(float(t[k]) for t in b), 6)) for k in ("pj", "fifo", "latest")],
    )
    assert sum(x["patterns"] for x in read("support.json")) == 78332
    for f in ["cpu_times.csv", "repeat_cpu.csv"]:
        x = [t for t in rows(f) if t["set"] == "frozen32"]
        print(
            f,
            [
                round(
                    median(
                        float(t["us_per_node"]) for t in x if t["implementation"] == k
                    ),
                    4,
                )
                for k in ("exchange", "projection_jm", "contracted_flow")
            ],
        )
    data = read("gpu_nodes.json")
    assert max(data["maxerr"].values()) < 1e-8
    for n, c in data["data"].items():
        ms = [
            1000 * median(median(t) for t in c["times"][m])
            for m in ("scan5", "iso7", "hull8", "min9")
        ]
        print("GPU", n, [round(t, 3) for t in ms], f"{1-ms[0]/ms[1]:.2%}")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O so that checks are enabled.")
    for family in ("smol", "qwen"):
        repeat(family)
        terminal(family)
    exact()
    print("v3 checks passed")
