import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
"""HumanEval, fixed output: two verifiers on an unchanged SmolLM2 pipeline. No tests or generated code executed."""
from bench import *
from tokenizers import Tokenizer
from adapt import adaptive_kernel
import hashlib


def read(f):
    return json.loads((root / "inputs" / f).read_text("utf8"))


@torch.inference_mode()
def fixed():
    conf = read("task.json")
    tok = Tokenizer.from_file(str(root / "models/135M/tokenizer.json"))
    src = read("humaneval_prompts.json")
    data = [tok.encode(d["text"], add_special_tokens=False).ids for d in src]
    n = len(data)
    D = conf["depth"]
    K = conf["fixed"]
    seeds = conf["seeds"]
    assert n == 164 and K == 128 and conf["T"] == 1 and D == 3
    rng = random.Random(420107)
    ids = sorted(range(n), key=lambda i: len(data[i]))
    order = {i: [(j + int(i % 2)) % 2 for j in range(len(seeds))] for i in ids}
    print("token lengths", min(map(len, data)), max(map(len, data)), flush=True)
    assert min(map(len, data)) > D
    torch.manual_seed(6619)
    # Single request. Original CUDA indexing offsets to a later request are all zero.
    eng = Engine(adaptive_kernel(code, modes), ("grow", "walk"))
    A = Net("135M", 1024)
    B = Net("1.7B", 1024)
    elapsed = time.perf_counter()
    done = 0
    cap = 0
    path = out / "equal.jsonl"
    if path.exists():
        for line in path.read_text("utf8").splitlines():
            t = json.loads(line)
            assert t["ix"] == ids[done] and len(t["rows"]) == 6
            done += 1
    for j, i in enumerate(ids):
        if j < done:
            continue
        cool()
        prompt = data[i]
        c = next(v for v in [256, 384, 512, 768, 1024] if v >= len(prompt) + K + D + 16 + D + 2)
        fresh = cap != c
        if fresh:
            if cap:
                del a
                gc.collect()
                torch.cuda.empty_cache()
            cap = c
            a = Batch(eng, A, B, 1, cap, D, 32, torch.tensor(1.0, device="cuda"))
            # Enlarge only diagnostic buffers and RNG rows. Capture after replacing tensors.
            del a.g
            a.noise = torch.rand((1, K, 256), device="cuda", dtype=torch.float64)
            a.stream = zeros((1, K, D + 3))
            a.hist = zeros((1, K, 2**D - 1, 80), torch.float64)
            a.z.zero_()
            a.z[:, 0] = 12
            a.g = graph(a.step, 1)
        a.prefill([prompt])

        def one(name, seed, quota):
            a.noise.copy_(torch.from_numpy(np.random.default_rng(seed + i).random((1, K, 256))))
            a.stream.fill_(-1)
            a.hist.zero_()
            a.z.copy_(a.init)
            a.z[:, 4] = modes.index(name)
            b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            st = time.perf_counter()
            b.record()
            r = 0
            sofar = 0
            while sofar < quota:
                # Until this many calls complete, even full paths cannot satisfy the quota.
                run = (quota - sofar + D) // (D + 1)
                assert r + run <= quota
                for _ in range(run):
                    a.g.replay()
                r += run
                sofar = int(a.z[0, 0].item()) - len(prompt) + 1
            e.record()
            e.synchronize()
            ms = (time.perf_counter() - st) * 1000.0
            buf = a.stream[0, :r].cpu().numpy().copy()
            h = buf[:, -2]
            assert (h >= 0).all() and (h <= D).all() and int(h.sum()) + r == sofar
            assert sofar - 1 - int(h[-1]) < quota <= sofar <= quota + D
            assert np.array_equal(buf[:, -1], len(prompt) - 1 + np.cumsum(h + 1) - h - 1)
            assert torch.isfinite(a.hist[:, :r]).all().item()
            assert (a.hist[:, :r, :, 64] != a.hist[:, :r, :, 65]).all().item()
            toks = [int(k) for line in buf for k in line[: int(line[-2]) + 1]][:quota]
            assert len(toks) == quota and 0 <= min(toks) <= max(toks) < 49152
            return dict(
                method=name,
                seed=seed,
                rounds=r,
                ms=ms,
                gpu_ms=b.elapsed_time(e),
                total=sofar,
                depth=h.tolist(),
                output=toks,
            )

        if fresh:
            for m in conf["methods_code"]:
                one(m, 114121, 12)
        rows = []
        for jseed, seed in enumerate(seeds):
            cool()
            names = conf["methods_code"]
            for name in names[::-1] if order[i][jseed] else names:
                rows.append(one(name, seed, K))
        row = dict(ix=i, id=src[i]["id"], len=len(prompt), cap=cap, rows=rows)
        with path.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        if j % 4 == 0 or j == n - 1:
            print(j + 1, "/", n, round(time.perf_counter() - elapsed), readtemp(), flush=True)


if __name__ == "__main__":
    fixed()
