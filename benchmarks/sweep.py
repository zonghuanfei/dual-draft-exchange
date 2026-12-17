from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import *


def sweep():
    from extension import additional

    additional(code)
    modes.extend(["no_swap", "no_swap_tree"])
    E = Engine("extension.cu", ("grow", "walk"))
    A = Net("135M", 4096)
    B = Net("1.7B", 4096)
    torch.manual_seed(54588)
    rng = random.Random(71931)
    items = json.loads((root / "inputs/bench.json").read_text("utf8"))
    ids = [j * 80 + i for j in range(6) for i in rng.sample(range(80), 8)]
    # Same group composition across depths and temperatures. One frozen subset and seed.
    R = 12
    seed = 574001
    buckets = list(groups(ids, 5, R, 4096, items))
    print("buckets", len(buckets), [(len(ix), cap) for ix, cap in buckets])
    reports = {}
    records = {}
    audit = {}
    begin = time.time()
    for L in [3, 2, 4, 5]:
        Ts = [1.0, 0.6, 0.3] if L == 5 else [1.0]
        prev = None
        for j, (ix, cap) in enumerate(buckets):
            cool()
            key = len(ix), cap
            if prev != key:
                if prev is not None:
                    del a
                    gc.collect()
                    torch.cuda.empty_cache()
                temp = torch.ones((), dtype=torch.float32, device="cuda")
                a = Batch(E, A, B, len(ix), cap, L, R, temp)
                prev = key
            a.prefill([items[i]["tokens"] for i in ix])
            for k, T in enumerate(Ts):
                if k:
                    cool()
                a.T.fill_(T)
                tag = "sens_" + str(L) + "_" + str(round(T * 10))
                if tag not in reports:
                    reports[tag] = []
                    records[tag] = []
                    audit[tag] = []
                arms = [0, 2, 3, 4, 6, 7, 8, 9] if L == 3 else [0, 2, 3, 4]
                rng.shuffle(arms)
                for idx, m in enumerate(arms):
                    if idx and idx % 2 == 0:
                        cool()
                    info, x = a.run(m, seed, ix)
                    info.update(temp=T, batch=j, offset=len(records[tag]))
                    reports[tag].append(info)
                    records[tag].extend(x)
                    if j == 0 or j == len(buckets) - 1:
                        audit[tag].append(
                            (
                                dict(
                                    m=info["method"],
                                    seed=seed + ix[0],
                                    R=R,
                                    nt=int(R + x[0, :, -2].sum()),
                                    index=ix[0],
                                ),
                                a.hist[0, :R].cpu().numpy().copy(),
                                x[0],
                            )
                        )
                dump(tag, reports[tag])
            print(L, j + 1, round(time.time() - begin, 1), flush=True)
        del a
        gc.collect()
        torch.cuda.empty_cache()
        for tag, rs in records.items():
            np.save(out / (tag + ".npy"), np.asarray(rs, dtype=np.int32))
            z = audit[tag]
            dump(tag + "_audit", [x[0] for x in z])
            np.savez(
                out / (tag + "_audit.npz"), hist=[x[1] for x in z], streams=[x[2] for x in z]
            )


if __name__ == "__main__":
    with torch.inference_mode():
        sweep()
