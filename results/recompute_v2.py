"""Recompute v2 tables from counters. Run from any directory with Python >=3.10."""

from collections import Counter, defaultdict
import csv
from math import fsum, isclose
from pathlib import Path
from statistics import mean, median
import sys

DEFAULT = Path(__file__).resolve().parent / "v2"


def load(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def groups(rows, *keys):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(r)
    return grouped


def count(rows, key):
    return sum(int(r[key]) for r in rows)


def report(rows, *, total="tokens", cycles="cycles", ms="wall_ms"):
    stats = {}
    for (m,), arm in groups(rows, "method").items():
        n = count(arm, total)
        sec = fsum(float(r[ms]) for r in arm) / 1000
        tau = n / count(arm, cycles)
        stats[m] = (tau, n / sec)
        print(f"{m:17} {tau:.4f} tokens/cycle   {n/sec:.2f} tokens/s")
    return stats


def compare(stats, a, b):
    x, y = (100 * (v / u - 1) for u, v in zip(stats[a], stats[b]))
    print(f"{b} vs {a}   yield {x:+.2f}%   throughput {y:+.2f}%")


def qwen():
    print("\nQwen2.5 / 480 prompts")
    rows, batches = load("Qwen_requests"), load("Qwen_batches")
    by_batch = groups(rows, "method", "seed", "batch")
    assert len(by_batch) == len(batches) == 1281
    seen = {}
    for b in batches:
        key = b["method"], b["seed"], b["batch"]
        arm = by_batch.pop(key)
        assert len(arm) == int(b["n"]) and count(arm, "tokens") == int(b["tokens"])
        ids = sorted(int(r["i"]) for r in arm)
        assert ids == seen.setdefault(b["batch"], ids)
        b["cycles"] = count(arm, "cycles")
        for r in arm:
            d = [int(r[k]) for k in ("cycles", "d1", "d2", "d3")]
            assert d == sorted(d, reverse=True) and min(d) >= 0 and sum(d) == int(r["tokens"])
    assert not by_batch and len(groups(rows, "method")) == 7
    for arm in groups(rows, "method", "seed").values():
        assert sorted(int(r["i"]) for r in arm) == list(range(480))
    if ROOT == DEFAULT:
        # Check every released seed, task and method against its independent summary.
        for s in load("Qwen_summary"):

            def keep(r):
                return r["method"] == s["method"] and s["seed"] in ("all", r["seed"])

            part = list(filter(keep, rows))
            seconds = fsum(float(r["wall_ms"]) for r in filter(keep, batches)) / 1000
            total, cycles = count(part, "tokens"), count(part, "cycles")
            for k, v in dict(
                wall_s=seconds,
                tokens=total,
                cycles=cycles,
                tau=total / cycles,
                tps=total / seconds,
            ).items():
                assert isclose(v, float(s[k]), rel_tol=1e-11)
            for (task,), subset in groups(part, "task").items():
                assert isclose(
                    count(subset, "tokens") / count(subset, "cycles"), float(s[task])
                )
    stats = report(batches)
    compare(stats, "univer", "hybrid")
    compare(stats, "no_swap_tree", "hybrid")
    arms = groups(rows, "method")
    print(
        "Additional accepted drafts at depths 1..3 relative to UniVer",
        [count(arms["hybrid",], k) - count(arms["univer",], k) for k in ("d1", "d2", "d3")],
    )


def fixed_length():
    print("\nHumanEval / 128 delivered tokens per request")
    rows = load("HumanEval_requests")
    assert len(rows) == 984
    for pair in groups(rows, "i", "seed").values():
        assert sorted(r["method"] for r in pair) == ["hybrid", "univer"]
        assert sorted(r["order"] for r in pair) == ["0", "1"]
    for (m,), arm in groups(rows, "method").items():
        assert len(arm) == 492 and count(arm, "tokens") == 62976
        assert all(128 <= int(r["computed"]) <= 131 for r in arm)
        for values in groups(arm, "seed").values():
            assert count(values, "order") == 82 and len(values) == 164
        avg = mean(float(r["wall_ms"]) for r in arm)
        print(f"{m:17} {avg:.2f} ms per request   {count(arm, 'rounds')} cycles")
    stats = report(rows, cycles="rounds")
    delta = (stats["hybrid"][1] / stats["univer"][1] - 1) * 100
    print(f"Delivered throughput change {delta:+.2f}%")


def replay():
    print("\nMatched Qwen2.5 trees / verifier and state write only")
    rows = load("Qwen_walk_pairs_us")
    assert len(rows) == len(groups(rows, "batch", "seed_idx")) == 36
    baseline = mean(float(r["prune"]) for r in rows)
    for name in ("hybrid", "prune", "last", "ratio", "route"):
        avg = mean(float(r[name]) for r in rows)
        wins = sum(float(r[name]) < float(r["prune"]) for r in rows)
        print(f"{name:17} {avg:.2f} us/batch   {100*(avg/baseline-1):+.2f}%   faster {wins}/36")


def panel(name, arms):
    print("\n" + name)
    rows = load(name + "_batches")
    assert len(rows) == 36 * len(arms)
    for matched in groups(rows, "seed", "batch").values():
        assert sorted(r["method"] for r in matched) == sorted(arms)
        assert sorted(int(r["order"]) for r in matched) == list(range(len(arms)))
        assert len({int(r["n"]) for r in matched}) == 1
    for r in rows:
        assert sum(
            int(r[k]) for k in ("skipped", "exchange", "direct", "saturated")
        ) == 7 * int(r["cycles"])
    for (m,), arm in groups(rows, "method").items():
        assert count(arm, "cycles") == 2592
        if len(arms) == 4:
            print(m, "certified nodes", count(arm, "direct") + count(arm, "saturated"))
            for same_seed in groups(arm, "seed").values():
                assert Counter(r["order"] for r in same_seed) == Counter("0123" * 3)
    stats = report(rows, total="total", ms="ms")
    if len(arms) == 4:
        for m in ("last", "ratio", "route"):
            compare(stats, "prune", m)
    else:
        compare(stats, "univer0", "univerF")
        compare(stats, "exchange0", "exchangeF")
        compare(stats, "univerF", "routeF")


def diagnostics():
    if (ROOT / "stages.csv").is_file():
        print("\nIndependent stage medians in milliseconds / batch size 8")
        for (model,), rows in groups(load("stages"), "model").items():
            timings = {
                k: median(float(r["ms"]) for r in samples)
                for (k,), samples in groups(rows, "stage").items()
            }
            print(model, {k: round(t, 4) for k, t in timings.items()})
            print(f"Verifier share {100 * timings['verify'] / timings['cycle']:.2f}%")
    if (ROOT / "branch_checks.csv").is_file():
        for (name,), rows in groups(load("branch_checks"), "panel").items():
            full = [r for r in load(name + "_batches") if r["method"] == "routeF"]
            certified = count(full, "direct") + count(full, "saturated")
            live = certified + count(full, "exchange")
            assert len(rows) == len(full) == 36 and certified == count(rows, "certified")
            err = max(float(r["max_error"]) for r in rows)
            print(
                f"{name}  certified {certified}/{live} live nodes ({100*certified/live:.2f}%)  max error {err:.3g}"
            )


if __name__ == "__main__":
    ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else DEFAULT
    qwen()
    fixed_length()
    replay()
    panel("Qwen_router_control", ["prune", "last", "ratio", "route"])
    for model in ("Smol", "Qwen"):
        panel(
            model + "_optim",
            ["univer0", "exchange0", "univerF", "exchangeF", "skipF", "routeF"],
        )
    diagnostics()
