from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_v3
from bench import *
import qnet


def js(p):
    return json.loads(p.read_text("utf8"))


def lines(p):
    return [json.loads(x) for x in p.read_text("utf8").splitlines()]


@torch.inference_mode()
def main(fam):
    q = fam == "qwen"
    dest = out / (fam + ".jsonl")
    schedule = js(runtime_v3.here / f"plan_{fam}.json")
    done = len(lines(dest)) if dest.exists() else 0
    if done == len(schedule):
        return
    torch.manual_seed(482776 if q else 33811)
    E = Engine("frozen_control.cu" if q else "paths_smol.cu", ("grow", "walk"))
    data = js(root / "inputs" / ("qinput.json" if q else "bench.json"))
    A, B = (
        [qnet.Net(k, 4096) for k in ["0.5B", "1.5B"]]
        if q
        else [Net(k, 4224) for k in ["135M", "1.7B"]]
    )
    prev = None
    start = time.perf_counter()
    for bi, b in enumerate(schedule):
        if bi < done:
            continue
        ix = b["ix"]
        cap = b["cap"]
        assert bi == b["batch"] and len(ix) * cap <= (4096 if q else 4224)
        fresh = prev != (len(ix), cap)
        cool()
        if fresh:
            if prev:
                del a
                gc.collect()
                torch.cuda.empty_cache()
            a = Batch(
                E,
                A,
                B,
                len(ix),
                cap,
                3,
                16,
                torch.tensor(1.0, device="cuda") if q else 1.0,
            )
            prev = (len(ix), cap)
        a.prefill([data[j]["tokens"] for j in ix])
        if fresh:
            for m in [2, 4]:
                a.run(m, 10034, ix, 3)
        rows = []
        levels = []
        for seed, order in b["pairs"]:
            cool()
            levels.append(readtemp())
            for name in order:
                meta, buf = a.run(modes.index(name), seed, ix)
                meta.update(position=len(rows), temp=1.0, outputs=buf.tolist())
                assert np.all((buf[:, :, :4] >= 0).sum(-1) == buf[:, :, -2] + 1)
                rows.append(meta)
        assert torch.isfinite(a.hist).all().item()
        row = dict(batch=bi, ix=ix, cap=cap, temperatures=levels, rows=rows)
        with dest.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        print(
            fam,
            bi + 1,
            len(schedule),
            "seconds",
            round(time.perf_counter() - start),
            "C",
            readtemp(),
            flush=True,
        )


if __name__ == "__main__":
    assert sys.argv[1] in ("smol", "qwen")
    main(sys.argv[1])
