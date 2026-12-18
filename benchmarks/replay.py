"""Replay one measured configuration without writing to the published data."""

import sys, csv, gc, json, argparse
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path[:0] = [str(BASE / "cuda"), str(BASE), str(ROOT)]
from prepare import FAMILIES
from reproduce import read

DATA = ROOT / "data"
SCHEDULE = json.loads((DATA / "schedule.json").read_text(encoding="utf8"))
MODES = {
    "Greedy": 0,
    "Traversal": 1,
    "RRSw": 5,
    "PI": 8,
    "UniVer": 10,
    "Split": 13,
    "interval": 21,
    "path": 8,
}


def groups(name):
    if name == "equivalent":
        for r in read(DATA / "equivalent.csv"):
            names = ["path", "interval"]
            if r["first"] == "interval":
                names.reverse()
            yield int(r["batch"]), int(r["seed"]), [
                dict(method=m, position=i) for i, m in enumerate(names)
            ]
        return
    z = defaultdict(list)
    for row in read(DATA / "decoding.csv"):
        if row["setting"] == name:
            z[int(row["batch"]), int(row["seed"])].append(row)
    for (batch, seed), arms in z.items():
        yield batch, seed, sorted(arms, key=lambda r: int(r["position"]))


def run(args):
    k = args.setting
    cfg = SCHEDULE["settings"]["qwen16" if k == "equivalent" else k]
    blocks = SCHEDULE["batches"][cfg["batches"]]
    family = cfg["model"]
    if args.plan_only:
        print(
            k,
            family,
            len(blocks),
            "batches",
            sum(len(x) for _, _, x in groups(k)),
            "timed runs",
        )
        return
    import numpy as np
    import torch, engine, net, qnet
    from forward import init, asfast
    from batch import Batch

    dest = args.output / k
    if dest.exists():
        raise FileExistsError(f"{dest} exists. Select a fresh output directory.")
    if args.capture and k not in ("split15", "split16"):
        raise ValueError("Use --capture with a split setting.")
    source = args.work / "inputs" / ("qinput.json" if family == "qwen" else "bench.json")
    inputs = json.loads(source.read_text(encoding="utf8"))
    assert len(inputs) == 480 and all(
        x["group"] == SCHEDULE["domains"][i // 80] for i, x in enumerate(inputs)
    )
    engine.cool()
    torch.manual_seed(20261218)
    kernel = engine.Engine("verify.cu", ("grow", "walk"))
    size = max(len(t["ids"]) * t["capacity"] for t in blocks)
    module = qnet if family == "qwen" else net
    with torch.inference_mode():
        A, B = [module.Net(z, size, args.work / "models" / z) for z in FAMILIES[family]]
        if cfg["fused"]:
            env = init()
            for model in (A, B):
                asfast(model, env)
        t = cfg["temperature"]
        temp = torch.tensor(float(t), device="cuda") if family == "qwen" else t
        dest.mkdir(parents=True)
        R = cfg["cycles"]
        current = None
        shape = None
        b = None
        pending = defaultdict(list)
        with (dest / "measurements.csv").open("x", encoding="utf8", newline="") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow("setting batch seed position method wall_ms hit_depths".split())
            for j, seed, arms in groups(k):
                if args.limit and j >= args.limit:
                    break
                block = blocks[j]
                ix = block["ids"]
                cap = block["capacity"]
                if j != current:
                    engine.cool()
                    fresh = (len(ix), cap) != shape
                    if fresh:
                        b = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        shape = (len(ix), cap)
                        b = Batch(kernel, A, B, len(ix), cap, cfg["quota"], R, temp)
                    b.prefill([inputs[i]["tokens"] for i in ix])
                    if fresh:
                        for r in arms:
                            b.run(MODES[r["method"]], 91234, ix, 2)
                    current = j
                engine.cool()
                first = None
                for r in arms:
                    m = r["method"]
                    meta, stream = b.run(MODES[m], seed, ix)
                    if k == "equivalent":
                        if first is None:
                            first = stream.copy()
                        elif not np.array_equal(first, stream):
                            raise ArithmeticError("Streams differ")
                    hits = " ".join("".join(map(str, seq)) for seq in stream[:, :, -2].tolist())
                    w.writerow([k, j, seed, r["position"], m, meta["wall"], hits])
                    if r.get("hit_depths", hits) != hits:
                        print("Depth variation", k, j, seed, m, flush=True)
                    if args.capture:
                        pending[j, m].append(b.hist[:, :R].cpu().numpy().copy())
                        if len(pending[j, m]) == 2:
                            hist = np.concatenate(pending.pop((j, m)), axis=1)
                            np.savez_compressed(dest / f"{k}-{m}-{j:03d}.npz", hist=hist)
                fp.flush()
                print(k, j, seed, flush=True)
        if pending:
            raise ValueError("Unpaired captures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=(*SCHEDULE["settings"], "equivalent"))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--output", type=Path, default=ROOT / "work/replay")
    parser.add_argument("--limit", type=int, help="First N batches for a smoke test")
    parser.add_argument(
        "--capture", action="store_true", help="Save local split traces for frozen.py"
    )
    run(parser.parse_args())
