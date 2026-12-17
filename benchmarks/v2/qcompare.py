"""Matched intervention panel. Chronological run order alternates. Retain all selected prompts."""

from pathlib import Path
import sys, json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qprobe import *
from localcost import sample_walk


@torch.inference_mode()
def main():
    conf = json.loads((root / "inputs/qtune.json").read_text("utf8"))
    R, D = conf["R"], conf["D"]
    seedlist = conf["seeds"]
    level = int(sys.argv[1])
    reuse = bool(int(sys.argv[2]))
    E, A, B, src = qenv()
    test = conf["arms"]
    assert D == 3 and conf["T"] == 1
    m = {"univer0": 2, "exchange0": 4, "univerF": 2, "exchangeF": 4, "skipF": 12, "routeF": 14}
    dest = out / "qtuned.jsonl"
    done = 0
    if dest.exists():
        for l in dest.read_text().splitlines():
            t = json.loads(l)
            assert (
                t["ix"] == conf["batches"][done][1]
                and t["level"] == level
                and t["reuse"] == reuse
                and len(t["rows"]) == 18
            )
            done += 1
    rng = random.Random(319117)
    prev = None
    start = time.perf_counter()
    for bi, (cap, ix) in enumerate(conf["batches"]):
        if bi % 2 == 0:
            e = rng.sample(test, len(test))
            plan = [e[i:] + e[:i] for i in (0, 2, 4)]
            rng.shuffle(plan)
        else:
            plan = [order[::-1] for order in plan]
        if bi < done:
            continue
        cool()
        fresh = prev != (cap, len(ix))
        if fresh:
            if prev:
                del ref, fast, run
                gc.collect()
                torch.cuda.empty_cache()
            ref = configure(E, A, B, len(ix), cap, D, R, 0, False)
            fast = configure(E, A, B, len(ix), cap, D, R, level, reuse)
            prev = (cap, len(ix))
        # Exactly the same prompt KV state in every arm. Two static graphs share model weights.
        A.level = B.level = 0
        ref.prefill([src[i]["tokens"] for i in ix])
        fast.init = ref.init
        if fresh:
            for name in test:
                run = ref if name.endswith("0") else fast
                run.run(m[name], 5781, ix, 2)
        rows = []
        checks = []
        for seed, order in zip(seedlist, plan):
            outputs = {}
            for k, name in enumerate(order):
                if k % 2 == 0:
                    cool()
                run = ref if name.endswith("0") else fast
                r, buf = run.run(m[name], seed, ix)
                counts, hist = stat(run, R)
                assert np.all((buf[:, :, : D + 1] >= 0).sum(-1) == buf[:, :, -2] + 1)
                outputs[name] = buf
                if name == "routeF":
                    checks.append(audit_hist(hist))
                r.update(temp=1, method=name, outputs=buf.tolist(), order=k, counts=counts)
                rows.append(r)
            assert np.array_equal(outputs["exchangeF"], outputs["skipF"])
        cool()
        microcosts = [sample_walk(fast, ix, ss) for ss in seedlist]
        with dest.open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(
                        batch=bi,
                        level=level,
                        reuse=reuse,
                        ix=ix,
                        cap=cap,
                        rows=rows,
                        checks=checks,
                        microcosts=microcosts,
                    ),
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
        print(
            "complete",
            bi + 1,
            len(conf["batches"]),
            len(ix),
            cap,
            round(time.perf_counter() - start),
            readtemp(),
            flush=True,
        )


if __name__ == "__main__":
    main()
