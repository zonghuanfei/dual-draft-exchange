import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import *
from adapt import adaptive_kernel
from qref import AR
from qnet import Net as Qwen


def read(p):
    return json.loads((root / "inputs" / p).read_text("utf8"))


@torch.inference_mode()
def trial():
    opt = read("task.json")
    D, T, R = opt["depth"], opt["T"], opt["rounds_spec"]
    seeds = opt["seeds"]
    methods = opt["methods_spec"]
    M = len(methods)
    torch.manual_seed(482776)
    rng = random.Random(18025)
    E = Engine(adaptive_kernel(code, modes), ("grow", "walk"))
    budget = 4096
    data = read("qinput.json")
    batches = list(groups(list(range(len(data))), D, R, budget, data))
    done = 0
    path = out / "qfull.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            t = json.loads(line)
            assert batches[done][0] == t["ix"] and len(t["rows"]) == M * len(seeds)
            done += 1
    print("BF16 Qwen2.5 Instruct", len(batches), "batches, starting", done, flush=True)
    A = Qwen("0.5B", budget)
    B = Qwen("1.5B", budget)
    print("KV MB", sum(x.kv.numel() * 2 for x in (A, B)) // 2**20, flush=True)
    prev = None
    start = time.perf_counter()
    for bi, (ix, c) in enumerate(batches):
        # Pair neighboring schedules with their reverse, balancing method position over length buckets.
        if bi % 2 == 0:
            base = rng.sample(methods, M)
            plan = [base[j * 2 :] + base[: j * 2] for j in range(3)]
            rng.shuffle(plan)
        else:
            plan = [list(reversed(x)) for x in plan]
        if bi < done:
            continue
        cool()
        fresh = prev != (len(ix), c)
        if fresh:
            if prev:
                del a, ar_only
                gc.collect()
                torch.cuda.empty_cache()
            a = Batch(E, A, B, len(ix), c, D, R, torch.tensor(float(T), device="cuda"))
            ar_only = AR(B, len(ix), c)
            prev = (len(ix), c)
        prompts = [data[i]["tokens"] for i in ix]
        a.prefill(prompts)
        ar_only.start = a.init[:, 0:1].clone()
        ar_only.first = a.init[:, 1:2].clone()
        if fresh:
            for k in ("hybrid", "univer"):
                a.run(modes.index(k), 10034, ix, 2)
            ar_only.run(ix, 10034, 2)
        rows = []
        plain = []
        for seed, order in zip(seeds, plan):
            for j, k in enumerate(
                order + ["autoregressive"] if (bi + seed) % 2 else ["autoregressive"] + order
            ):
                if k == "autoregressive":
                    cool()
                    base = ar_only.run(ix, seed)
                    plain.append(base)
                    continue
                if j % 3 == 0:
                    cool()
                meta, buf = a.run(modes.index(k), seed, ix)
                h = a.hist[:, :R]
                assert torch.isfinite(h).all().item() and torch.isfinite(a.logits).all().item()
                probs = h[:, :, :, [66, 67, 68, 69, 77, 78]]
                assert probs.amin().item() > -1.0e-8 and probs.amax().item() < 1 + 1.0e-8
                assert (h[:, :, :, 67] + h[:, :, :, 68]).amax().item() < 1 + 1.0e-8
                assert np.all((buf[:, :, : D + 1] >= 0).sum(-1) == buf[:, :, -2] + 1)
                assert buf[:, :, : D + 1].max() < 151936
                meta.update(
                    temp=T, order=j, outputs=buf.tolist(), dtype="bfloat16", finite=True
                )
                rows.append(meta)
        with path.open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(batch=bi, cap=c, ix=ix, rows=rows, ar=plain),
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
        print(
            bi + 1,
            "/",
            len(batches),
            len(ix),
            c,
            round(time.perf_counter() - start),
            readtemp(),
            torch.cuda.max_memory_reserved() // 2**20,
            flush=True,
        )


if __name__ == "__main__":
    trial()
