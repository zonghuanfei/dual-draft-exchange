"""Check and time the three complete allocation kernels in Table A1."""

import argparse, csv, sys, statistics as st
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks/cuda")]
from dual_draft import PathPlan


def cases():
    with np.load(ROOT / "data/nodes.npz", allow_pickle=False) as z:
        q, p, ids = z["q"], z["p"], z["ids"]
    assert q.shape == p.shape == (1920, 32) and ids.shape == (1920, 3)
    x = []
    y = []
    for a, b, h in zip(q, p, ids):
        a = a / a.sum()
        t = np.r_[b, max(0.0, 1 - b.sum())]
        t /= t.sum()
        plan = PathPlan(a, t, 3)
        row = np.zeros(32)
        row[h] = 1
        x.append(np.r_[a, t[:32], row])
        m = np.zeros(32)
        res = np.zeros(32)
        m[h], left = plan.branches(h)
        res[plan.order] = np.maximum(0.0, plan.p - plan.v)
        y.append(np.r_[m, res, plan.miss, left, plan.conditional(h)])
    perm = np.random.default_rng(314153).permutation(len(x))
    return np.array(x)[perm], np.array(y)[perm]


def bench(time_kernels):
    import torch, engine

    x, y = cases()
    keys = ["full0", "full1", "full2"]
    names = ["path", "interval", "factored"]
    engine.cool()
    kernel = engine.Engine("solver.cu", keys)
    engine.Engine("verify.cu", ("grow", "walk"))
    engine.Engine("forward.cu", ("squares", "normscale", "rotary_cache", "gate"))
    stream = torch.cuda.Stream()
    rows = []
    with torch.cuda.stream(stream):
        X = torch.tensor(x, dtype=torch.float64, device="cuda")
        result = torch.empty((len(x), 99), device="cuda", dtype=torch.float64)
        for key in keys:
            result.fill_(float("nan"))
            kernel.launch(key, [X, result, 3], len(x), 32)
            error = float(np.max(abs(result.cpu().numpy() - y)))
            if not error < 1e-8:
                raise ArithmeticError((key, error))
            print(names[keys.index(key)], "max abs. error", error)
        if not time_kernels:
            return
        for cnt in [1, 32, 256, 1920]:
            engine.cool()
            calls = 32 if cnt < 512 else 12
            graphs = {}
            for key in keys:
                for _ in range(4):
                    kernel.launch(key, [X, result, 3], cnt, 32)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for _ in range(calls):
                        kernel.launch(key, [X, result, 3], cnt, 32)
                graph.replay()
                graphs[key] = graph
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for i in range(18):
                shift = (i // 2) % len(keys)
                order = keys[shift:] + keys[:shift]
                if i % 2:
                    order.reverse()
                for pos, key in enumerate(order):
                    a.record()
                    graphs[key].replay()
                    b.record()
                    b.synchronize()
                    rows.append(
                        [
                            cnt,
                            names[keys.index(key)],
                            i,
                            pos,
                            calls,
                            1000 * a.elapsed_time(b) / calls,
                        ]
                    )
            print(
                cnt,
                "nodes, median us",
                [
                    (n, round(st.median(r[-1] for r in rows if r[0] == cnt and r[1] == n), 3))
                    for n in names
                ],
            )
    (ROOT / "work").mkdir(exist_ok=True)
    with (ROOT / "work/solver.csv").open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow("nodes method repeat position calls time_us".split())
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--time",
        action="store_true",
        help="Run the timing sweep after checking the CUDA results.",
    )
    bench(ap.parse_args().time)
