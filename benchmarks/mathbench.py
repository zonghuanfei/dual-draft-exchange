import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
"""Matched, new seeds. Compare a proposal rule that uses only the draft's own confidence.
The gate is fixed at 1/2, before observing target probabilities, candidate draws, or domain.
"""
from bench import *
from adapt import adaptive_kernel


def main():
    name = adaptive_kernel(code, modes)
    torch.manual_seed(51349)
    E = Engine(name, ("grow", "walk"))
    A = Net("135M", 4224)
    B = Net("1.7B", 4224)
    source = json.loads((root / "inputs/bench.json").read_text()) + json.loads(
        (root / "inputs/gsm_tokens.json").read_text()
    )
    for tag, ids in [("repeat", range(320, 400)), ("newmath", range(480, 640))]:
        rng = random.Random(634832)
        R = 16
        batches = list(groups(list(ids), 3, R, 4224, source))
        print(tag, len(batches), len(ids), flush=True)
        prev = None
        logs = (
            json.loads((out / (tag + ".json")).read_text())
            if (out / (tag + ".json")).exists()
            else []
        )
        assert len(logs) % 20 == 0
        proof = []
        for bi, (ix, cap) in enumerate(batches):
            first = rng.sample([2, 4, 6, 10, 11], 5)
            orders = [first[j:] + first[:j] for j in range(4)]
            rng.shuffle(orders)
            if bi < len(logs) // 20:
                continue
            cool()
            fresh = prev != (len(ix), cap)
            if fresh:
                if prev:
                    del a
                    gc.collect()
                    torch.cuda.empty_cache()
                a = Batch(E, A, B, len(ix), cap, 3, R, 1.0)
                prev = (len(ix), cap)
            a.prefill([source[i]["tokens"] for i in ix])
            if fresh:
                a.run(2, 67881, ix, 2)
            for seed, order in zip([4322207, 5513819, 6923107, 8731547], orders):
                cool()
                for m in order:
                    info, x = a.run(m, seed, ix)
                    info.update(batch=bi, outputs=x.tolist())
                    logs.append(info)
                    if seed == 4322207 and (bi == 0 or bi == len(batches) - 1):
                        proof.append(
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
            dump(tag, logs)
            print(tag, bi + 1, len(batches), len(ix), flush=True)
        if prev:
            del a
            gc.collect()
            torch.cuda.empty_cache()
        if proof:
            dump(tag + "_audit", [x[0] for x in proof])
            np.savez(
                out / (tag + "_audit.npz"),
                hist=[x[1] for x in proof],
                streams=[x[2] for x in proof],
            )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
