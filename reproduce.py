"""Rebuild all numerical tables and depth curves with Python's standard library."""

from pathlib import Path
import argparse, csv, json, math, statistics as st
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parent
METHODS = ("RRSw", "Traversal", "Greedy", "UniVer", "PI")
PRIMARY = ("qwen16", "smol16", "mixed")
SWEEP = ("D3T03", "D3T06", "D3T10", "D5N15", "D5N31")


def check(cond, key):
    if not cond:
        raise ValueError(f"Inconsistent record: {key}")


def read(f):
    with f.open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def pct(a, b):
    return 100 * (a / b - 1)


def store(out, n, header, rows):
    out.mkdir(exist_ok=True, parents=True)
    with (out / n).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows([[f"{i:.9f}" if isinstance(i, float) else i for i in r] for r in rows])


def stats(group):
    rounds = sum(x[2] for x in group)
    count = sum(x[3] for x in group)
    return count / rounds, 1000 * count / math.fsum(x[4] for x in group), rounds, count


def decoding(schedule, records):
    groups = defaultdict(list)
    seeds = defaultdict(set)
    order = defaultdict(dict)
    tasks = defaultdict(list)
    depths = defaultdict(Counter)
    for r in records:
        k = r["setting"]
        name = r["method"]
        b = int(r["batch"])
        seed = int(r["seed"])
        cfg = schedule["settings"][k]
        blocks = schedule["batches"][cfg["batches"]]
        check(0 <= b < len(blocks), b)
        label = (k, b, seed)
        z = order[label]
        pos = int(r["position"])
        check(name not in z and pos >= 0 and pos not in z.values(), label)
        z[name] = pos
        seq = r["hit_depths"].split()
        ids = blocks[b]["ids"]
        check(len(seq) == len(ids), label)
        total = 0
        cycles = 0
        for h, i in zip(seq, ids):
            check(
                h.isascii()
                and h.isdigit()
                and len(h) == cfg["cycles"]
                and max(map(int, h)) <= len(cfg["quota"]),
                label,
            )
            val = [int(y) for y in h]
            depths[k, name].update(val)
            n = len(val) + sum(val)
            tasks[k, name, schedule["domains"][i // 80]].append(n / len(val))
            total += n
            cycles += len(val)
        ms = float(r["wall_ms"])
        check(0 < ms < math.inf, label)
        groups[k, name].append((b, seed, cycles, total, ms))
        seeds[k].add(seed)
    for k, cfg in schedule["settings"].items():
        check(len(seeds[k]) == (4 if k in PRIMARY[:2] else 2), k)
        arms = METHODS if not k.startswith("split") else ("PI", "Split")
        for b in range(len(schedule["batches"][cfg["batches"]])):
            for seed in seeds[k]:
                check(set(order[k, b, seed]) == set(arms), (k, b, seed))
    return groups, seeds, depths, tasks


def tables(data, out):
    schedule = json.loads((data / "schedule.json").read_text(encoding="utf8"))
    records = read(data / "decoding.csv")
    groups, seeds, depths, tasks = decoding(schedule, records)
    check(len(records) == 1418, "timing count")
    totals = {k: stats(g) for k, g in groups.items()}
    summary = []
    reach = []
    domains = []
    byseed = []
    pi = []
    for k in PRIMARY + SWEEP:
        ref = totals[k, "RRSw"]
        ours = totals[k, "PI"]
        for m in METHODS:
            y, sp, n, count = totals[k, m]
            sy = []
            for s in sorted(seeds[k]):
                syield, stps, sn, sc = stats([r for r in groups[k, m] if r[1] == s])
                sy.append(syield)
                byseed.append([k, m, s, sn, sc, syield, stps])
            check(abs(st.mean(sy) - y) < 1e-12, (k, m))
            hist = depths[k, m]
            reachp = [
                sum(v for h, v in hist.items() if h >= i) / n
                for i in range(1, 1 + len(schedule["settings"][k]["quota"]))
            ]
            check(abs(1 + sum(reachp) - y) < 1e-12, "depth sum")
            for i, v in enumerate(reachp, 1):
                reach.append([k, m, i, v])
            for t in schedule["domains"]:
                u = tasks[k, m, t]
                if u:
                    domains.append(
                        [
                            k,
                            t,
                            m,
                            len(u) // len(seeds[k]),
                            st.mean(u),
                            pct(st.mean(tasks[k, "PI", t]), st.mean(u)),
                        ]
                    )
            summary.append(
                [k, m, n, count, y, st.stdev(sy), sp, pct(y, ref[0]), pct(sp, ref[1])]
            )
            if m != "PI":
                pi.append([k, m, pct(ours[0], y), pct(ours[1], sp)])
            if m == "UniVer":
                print(
                    f"{k:10}  PI vs UniVer   yield {pct(ours[0],y):+6.2f}%   decode {pct(ours[1],sp):+6.2f}%"
                )
    h = "setting method request_cycles tokens tau sd_tau tokens_per_second tau_pct_vs_RRSw tps_pct_vs_RRSw"
    store(out, "table1.csv", h, summary[:15])
    store(out, "table3.csv", h, summary[15:])
    store(out, "by_seed.csv", "setting method seed request_cycles tokens tau tps", byseed)
    store(out, "by_task.csv", "setting domain method requests tau PI_gain_pct", domains)
    store(out, "PI_comparisons.csv", "setting baseline yield_gain_pct tps_gain_pct", pi)
    store(out, "depths.csv", "setting method depth probability_at_least_depth", reach)
    tab = []
    for k, cohort in [("split15", 72), ("split16", 96)]:
        x, y = totals[k, "PI"], totals[k, "Split"]
        check(x[2] == y[2] == 32 * cohort, "cohort size")
        tab.append(
            ["live", cohort, "joint_vs_split", "", x[0], y[0], pct(x[0], y[0]), pct(x[1], y[1])]
        )
    frozen = defaultdict(dict)
    for r in read(data / "frozen.csv"):
        cohort = int(r["cohort"])
        g = frozen[r["control"], cohort, r["history"]]
        i = int(r["row"])
        check(i not in g and int(r["rounds"]) == 32, i)
        g[i] = (float(r["test_yield"]), float(r["control_yield"]))
    check(len(frozen) == 7 and sum(map(len, frozen.values())) == 600, "frozen rows")
    for name in ["joint_vs_split", "integrated_vs_draw"]:
        for control, n, history in sorted(frozen):
            if name != control:
                continue
            g = frozen[control, n, history]
            check(set(g) == set(range(n)), "frozen coverage")
            x, y = map(st.mean, zip(*g.values()))
            tab.append(["frozen", n, control, history, x, y, pct(x, y), ""])
    store(
        out,
        "table2.csv",
        "source prompts contrast history test_tau control_tau tau_gain_pct tps_gain_pct",
        tab,
    )

    def triples():
        measures = defaultdict(dict)
        for r in read(data / "solver.csv"):
            v = measures[int(r["nodes"]), r["method"]]
            key = int(r["repeat"])
            check(key not in v, key)
            v[key] = float(r["time_us"])
        check(len(measures) == 12, "solver combinations")
        for n in [1, 32, 256, 1920]:
            t = [measures[n, i] for i in ["interval", "factored", "path"]]
            check(all(set(a) == set(range(18)) for a in t), n)
            a, b, c = [st.median(v.values()) for v in t]
            yield n, a, b, c, -pct(c, a), -pct(c, b)

    store(
        out,
        "tableA1.csv",
        "nodes interval_us factored_us path_us saved_vs_interval_pct saved_vs_factored_pct",
        list(triples()),
    )
    pairs = read(data / "equivalent.csv")
    check(len(pairs) == len({(z["batch"], z["seed"]) for z in pairs}) == 32, "equivalent runs")
    y = sum(int(a["emitted"]) for a in pairs)
    check(all(int(z["token_mismatches"]) == 0 for z in pairs), "token identity")
    fast = sum(float(z["path_ms"]) < float(z["interval_ms"]) for z in pairs)
    x, y2 = [
        1000 * y / math.fsum(float(z[a + "_ms"]) for z in pairs) for a in ("path", "interval")
    ]
    store(
        out,
        "equivalent.csv",
        "tokens path_tps interval_tps tps_change_pct faster_pairs total_pairs",
        [[y, x, y2, pct(x, y2), fast, len(pairs)]],
    )
    print(
        f"{len(records)} timed arms, 600 frozen estimates, 216 solver measurements and 32 equivalent pairs checked."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--output", type=Path, default=ROOT / "work" / "tables")
    args = ap.parse_args()
    if args.output.resolve() == args.data.resolve():
        raise SystemExit("Choose a different output folder")
    tables(args.data, args.output)
