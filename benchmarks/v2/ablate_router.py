"""Four matched verification policies, identical post-prefill backend, 72 Qwen inputs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qprobe import *


@torch.inference_mode()
def main():
    opt = json.loads((root / "inputs/qtune.json").read_text("utf8"))
    fixed = json.loads((root / "inputs/router_control.json").read_text("utf8"))
    D = opt["D"]
    R = opt["R"]
    seeds = opt["seeds"]
    assert D == 3 and R == 12 and len(seeds) == 3 and len(opt["batches"]) == 12
    E, A, B, src = qenv()
    dest = out / "ablate_router.jsonl"
    done = 0
    if dest.exists():
        for l in dest.read_text("utf8").splitlines():
            z = json.loads(l)
            assert len(z["rows"]) == 12 and z["ix"] == opt["batches"][done][1]
            done += 1
    prev = None
    start = time.perf_counter()
    for i, (cap, ix) in enumerate(opt["batches"]):
        if i < done:
            continue
        cool()
        fresh = prev != (len(ix), cap)
        if fresh:
            if prev:
                del a
                gc.collect()
                torch.cuda.empty_cache()
            a = configure(E, A, B, len(ix), cap, D, R, 4, False)
            prev = (len(ix), cap)
        A.level = B.level = 0
        a.prefill([src[j]["tokens"] for j in ix])
        if fresh:
            for k in fixed["methods"]:
                a.run(modes.index(k), 5781, ix, 2)
        rows = []
        for j, seed in enumerate(seeds):
            order = fixed["orders"][i][j]
            for p, k in enumerate(order):
                if p % 2 == 0:
                    cool()
                r, buf = a.run(modes.index(k), seed, ix)
                counts, hist = stat(a, R)
                assert np.all((buf[:, :, : D + 1] >= 0).sum(-1) == buf[:, :, -2] + 1)
                check = audit_hist(hist)
                r.update(
                    temp=1, method=k, order=p, counts=counts, audit=check, outputs=buf.tolist()
                )
                rows.append(r)
        with dest.open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(batch=i, ix=ix, cap=cap, rows=rows),
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
        print("complete", i + 1, 12, round(time.perf_counter() - start), readtemp(), flush=True)


if __name__ == "__main__":
    main()
