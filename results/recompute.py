"""Recompute all headline figures using Python only. No prompt or model required."""

from collections import defaultdict
from pathlib import Path
import csv
import json
import math
import sys

HERE = Path(__file__).resolve().parent


def aggregate():
    stats = defaultdict(lambda: [0, 0, 0.0])
    seen = set()
    matched = {}
    with (HERE / "batch_counts.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            tag, method, seed = row["study"], row["method"], row["seed"]
            n = int(row["rounds"])
            ids = tuple(map(int, row["prompt_indices"].split()))
            tokens = list(map(int, row["emitted_per_prompt"].split()))
            assert len(ids) == len(tokens)
            key = (tag, row["batch"])
            assert matched.setdefault(key, ids) == ids
            for i, v in zip(ids, tokens):
                k = tag, method, seed, i
                assert k not in seen and n <= v <= (int(row["depth"]) + 1) * n
                seen.add(k)
            rec = stats[tag, method]
            rec[0] += sum(tokens)
            rec[1] += n * len(ids)
            rec[2] += float(row["wall_ms"])
    assert len([x for x in seen if x[0] == "spec"]) == 6 * 3 * 480
    return {k: (t / r, 1000 * t / w) for k, (t, r, w) in stats.items()}


def main():
    results = aggregate()
    main = json.loads((HERE / "summary.json").read_text())
    read = lambda tag: json.loads((HERE / (tag + "_summary.json")).read_text())
    for (tag, method), (tau, tps) in results.items():
        if tag == "plain":
            ref = read(tag)
        else:
            ref = main[tag]["by_method"][method] if tag in main else read(tag)["methods"][method]
            assert math.isclose(tau, ref["tpr"], rel_tol=1e-10)
        assert math.isclose(tps, ref["tps"], rel_tol=1e-10)
    print(f"Verified {len(results)} method/study totals against the released summaries.")
    print(f"{'study':16} {'variant':13} {'vs':14} {'tokens/cycle':>13} {'tokens/s':>10}")
    for tag, x, y in [
        ("spec", "hybrid", "rrsw"),
        ("spec", "hybrid", "univer"),
        ("spec", "hybrid", "ar"),
        ("ablate", "hybrid", "no_swap_tree"),
        ("ablate", "hybrid", "univer"),
        ("repeat", "hybrid", "univer"),
        ("newmath", "hybrid", "univer"),
        ("hold", "hybrid", "univer"),
        ("hold", "gate", "univer"),
        ("swap_target", "hybrid", "univer"),
    ]:
        a, b = results[tag, x]
        c, d = results["plain" if y == "ar" else tag, y]
        delta = f"{a/c-1:+.2%}" if y != "ar" else "n/a"
        print(f"{tag:16} {x:13} {y:14} {delta:>13} {b/d-1:+10.2%}")


if __name__ == "__main__":
    main()
