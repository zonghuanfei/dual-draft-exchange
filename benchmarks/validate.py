import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
"""Preselected follow-ups, using fixed IDs in inputs/validation.json."""
from bench import *
from extension import additional
from low import make_stable


def main(tag):
    torch.manual_seed(557733)
    rng = random.Random(519977)
    conf = json.loads((root / "inputs/validation.json").read_text("utf8"))
    t = conf["tests"][tag]
    R = conf["R"]
    L = t["depth"]
    T = t["temperature"]
    budget = t["budget"]
    from adapt import adaptive_kernel

    name = adaptive_kernel(code, modes)
    t["methods"] += dict(hold=["gate", "hybrid_raw"], ablate=["tail", "gate"], swap_target=[])[
        tag
    ]
    if tag == "swap_target":
        import net

        net.dt = torch.bfloat16
        print("BF16 replacement study, check all logged probabilities")
    E = Engine(name, ("grow", "walk"))
    A = Net(t["draft"], budget)
    B = Net(t["target"], budget)
    inputs = json.loads((root / "inputs/bench.json").read_text("utf8"))
    batches = list(groups(conf["ids"], L, R, budget, inputs))
    print(tag, len(batches), len(conf["ids"]), t)
    method = [modes.index(k) for k in t["methods"]]
    n = len(method)
    per = n * len(conf["seeds"])
    prev = None
    logs = (
        json.loads((out / (tag + ".json")).read_text())
        if (out / (tag + ".json")).exists()
        else []
    )
    assert len(logs) % per == 0
    proof = []
    for bi, (ix, cap) in enumerate(batches):
        first = rng.sample(method, n)
        orders = [first[j:] + first[:j] for j in range(3)]
        rng.shuffle(orders)
        if bi < len(logs) // per:
            assert logs[bi * per]["ix"] == ix
            continue
        cool()
        fresh = prev != (len(ix), cap)
        if fresh:
            if prev:
                del a
                gc.collect()
                torch.cuda.empty_cache()
            temp = torch.tensor(T, dtype=torch.float32, device="cuda")
            a = Batch(E, A, B, len(ix), cap, L, R, temp)
            prev = (len(ix), cap)
        a.prefill([inputs[i]["tokens"] for i in ix])
        if fresh:
            a.run(2, 876481, ix, 2)
        for seed, order in zip(conf["seeds"], orders):
            cool()
            for m in order:
                info, x = a.run(m, seed, ix)
                if tag == "swap_target":
                    if not torch.isfinite(a.hist[:, :R]).all().item():
                        raise ArithmeticError(("invalid probability", bi, m, seed))
                    info["dtype"] = "bfloat16"
                    info["finite_internal"] = True
                info.update(temp=T, batch=bi, outputs=x.tolist())
                logs.append(info)
                if seed == conf["seeds"][0] and (bi == 0 or bi == len(batches) - 1):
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
    if proof:
        dump(tag + "_audit", [x[0] for x in proof])
        np.savez(
            out / (tag + "_audit.npz"), hist=[x[1] for x in proof], streams=[x[2] for x in proof]
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main(sys.argv[1])
