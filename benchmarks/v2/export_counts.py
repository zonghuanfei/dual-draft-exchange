"""Export only public counters from locally reproduced runs. No tokens or text are saved."""

import csv
import json
from pathlib import Path
from statistics import median

WORK = Path(__file__).resolve().parents[1] / "work"
RUN = WORK / "results" / "v2"


def read(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def export(run, inputs, dest):
    dest.mkdir(parents=True, exist_ok=True)

    def save(name, rows):
        path = dest / (name + ".csv")
        with path.open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))

    stages = []
    for name, model in (("probe", "SmolLM2"), ("qprobe", "Qwen2.5")):
        path = run / (name + ".json")
        if not path.exists():
            continue
        src = json.loads(path.read_text("utf8"))
        if name == "probe":
            parts, sub, whole = src["basecost"], src["micro3"], src["system"]["0_0"]
        else:
            batch = src["batch"]
            parts, sub, whole = batch["split"], batch["micro"], batch["level0"]["ms"]
        times = dict(
            draft=parts["draft"], target=parts["target"], verify=sub["hybrid"], cycle=whole
        )
        if name == "qprobe":
            times.update(batch["head"])
        for key, values in times.items():
            stages.extend(
                dict(model=model, stage=key, repeat=i, ms=t) for i, t in enumerate(values, 1)
            )
    if stages:
        save("stages", stages)

    if (run / "equal.jsonl").exists():
        rows = []
        for r in read(run / "equal.jsonl"):
            for k, z in enumerate(r["rows"]):
                assert z["total"] == sum(z["depth"]) + z["rounds"] >= 128
                rows.append(
                    dict(
                        i=r["ix"],
                        task_id=r["id"],
                        prompt_len=r["len"],
                        seed=z["seed"],
                        order=k % 2,
                        method=z["method"],
                        tokens=128,
                        computed=z["total"],
                        rounds=z["rounds"],
                        wall_ms=z["ms"],
                        event_ms=z["gpu_ms"],
                    )
                )
        assert len(rows) == 984
        rows.sort(key=lambda r: (r["i"], r["seed"], r["order"]))
        save("HumanEval_requests", rows)

    if (run / "qfull.jsonl").exists():
        data = json.loads((inputs / "qinput.json").read_text("utf8"))
        rows, batches = [], []
        for r in read(run / "qfull.jsonl"):
            for z in r["rows"] + r["ar"]:
                m = z.get("method", "autoregressive")
                total = 0
                assert len(z["outputs"]) == len(z["ix"]) == z["n"]
                for i, buf in zip(z["ix"], z["outputs"]):
                    levels = [0] * z["R"] if m == "autoregressive" else [a[-2] for a in buf]
                    assert len(levels) == z["R"]
                    tokens = z["R"] + sum(levels)
                    total += tokens
                    rows.append(
                        dict(
                            batch=r["batch"],
                            task=data[i]["group"],
                            i=i,
                            id=data[i]["id"],
                            method=m,
                            seed=z["seed"],
                            cycles=z["R"],
                            tokens=tokens,
                            **{f"d{j}": sum(d >= j for d in levels) for j in (1, 2, 3)},
                        )
                    )
                batches.append(
                    dict(
                        batch=r["batch"],
                        method=m,
                        seed=z["seed"],
                        wall_ms=z["wall"],
                        cuda_ms=z["gpu"],
                        n=z["n"],
                        tokens=total,
                    )
                )
        assert len(rows) == 10080
        save("Qwen_requests", rows)
        save("Qwen_batches", batches)

    audits = []
    for raw, name in (
        ("tuned", "Smol_optim"),
        ("qtuned", "Qwen_optim"),
        ("ablate_router", "Qwen_router_control"),
    ):
        if not (run / (raw + ".jsonl")).exists():
            continue
        rows, costs = [], []
        for r in read(run / (raw + ".jsonl")):
            if raw != "ablate_router":
                for k, check in enumerate(r["checks"], 1):
                    audits.append(
                        dict(
                            panel=name,
                            batch=r["batch"],
                            seed_idx=k,
                            certified=check["count"],
                            max_error=check["maxerr"],
                        )
                    )
            for z in r["rows"]:
                n = z["n"]
                cycles = n * z["R"]
                total = cycles + sum(a[-2] for b in z["outputs"] for a in b)
                counts = {
                    key: int(z["counts"][key])
                    for key in ("skipped", "exchange", "direct", "saturated")
                }
                row = dict(
                    batch=r["batch"],
                    seed=z["seed"],
                    method=z["method"],
                    order=z["order"],
                    n=n,
                    total=total,
                    cycles=cycles,
                    ms=z["wall"],
                    **counts,
                )
                if raw == "ablate_router":
                    row.update(gpu_ms=z["gpu"])
                else:
                    row.update(cap=r["cap"], calls=z["R"], gpu=z["gpu"])
                rows.append(row)
            for k, entry in enumerate(r.get("microcosts", []), 1):
                costs.append(
                    dict(
                        batch=r["batch"],
                        seed_idx=k,
                        n=len(r["ix"]),
                        **{
                            m: median(entry[m]["ms"]) * 1000
                            for m in ("hybrid", "prune", "last", "route", "ratio")
                        },
                    )
                )
        assert len(rows) == (144 if raw == "ablate_router" else 216)
        save(name + "_batches", rows)
        if raw == "qtuned":
            assert len(costs) == 36
            save("Qwen_walk_pairs_us", costs)
    if audits:
        save("branch_checks", audits)


if __name__ == "__main__":
    export(RUN, WORK / "inputs", RUN / "counts")
