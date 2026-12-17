from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_v3
from qprobe import *
import hashlib

arms = [12, 16, 13]


def replay(a, ix, seed, order):
    _, buf = a.run(4, seed, ix, 1)

    def step():
        a.z.copy_(orig)
        a.e.launch(
            "walk",
            [
                a.z,
                a.logits,
                a.saved,
                a.noise,
                a.words,
                a.id,
                a.first,
                a.stream,
                a.hist,
                a.L,
                2,
                0,
            ],
            a.nb,
            32,
        )

    data = {modes[m]: dict(times=[]) for m in arms}
    ref = None
    for m in list(order) + list(reversed(order)):
        a.hist.zero_()
        a.stream.fill_(-1)
        orig = a.init.clone()
        orig[:, 4] = m
        times = timer(step, 32, 6)
        check = a.stream[:, :1].cpu().numpy()
        if m == 12:
            assert np.array_equal(buf, check)
        counts, h = stat(a, 1)
        if ref is None:
            ref = h.copy()
        assert np.array_equal(h[..., :67], ref[..., :67])
        assert np.array_equal(h[:, :, :3, 67:69], ref[:, :, :3, 67:69])
        k = modes[m]
        data[k]["times"].append(times)
        data[k]["counts"] = counts
    return data


@torch.inference_mode()
def main(family):
    assert family in ["qwen", "smol"]
    oq = family == "qwen"
    opt = json.loads(
        (root / "inputs" / ("qtune.json" if oq else "tune.json")).read_text("utf8")
    )
    D = opt["D"]
    R = opt["R"]
    seeds = opt["seeds"]
    assert D == 3 and R == 12 and len(seeds) == 3 and len(opt["batches"]) == 12
    E, A, B, src = qenv() if oq else environment()
    assert [modes[m] for m in arms] == ["prune", "last_ratio", "last"]
    reverse = "--reverse" in sys.argv
    dest = out / (family + ("_reverse.jsonl" if reverse else "_last.jsonl"))
    done = 0
    if dest.exists():
        for l in dest.read_text("utf8").splitlines():
            z = json.loads(l)
            assert len(z["rows"]) == 9 and z["ix"] == opt["batches"][done][1]
            done += 1
    prev = None
    start = time.perf_counter()
    perm = list(itertools.permutations(arms))
    seq = [perm * 2 for s in seeds]
    for s, orders in enumerate(seq):
        random.Random(64022 + s).shuffle(orders)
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
            a = configure(E, A, B, len(ix), cap, D, R, 4 if oq else 1, False)
            prev = (len(ix), cap)
        A.level = B.level = 0
        a.prefill([src[j]["tokens"] for j in ix])
        if fresh:
            for m in arms:
                a.run(m, 5781, ix, 2)
        rows = []
        locked = []
        for j, seed in enumerate(seeds):
            order = seq[j][i][::-1] if reverse else seq[j][i]
            saved = {}
            for pos, m in enumerate(order):
                if pos % 2 == 0:
                    cool()
                r, buf = a.run(m, seed, ix)
                counts, h = stat(a, R)
                assert np.all((buf[:, :, : D + 1] >= 0).sum(-1) == buf[:, :, -2] + 1)
                assert not (h[:, :, :3, 72] > 0).any()
                assert m == 13 or counts["saturated"] == 0
                assert m != 12 or counts["direct"] == 0
                saved[modes[m]] = h.copy()
                r.update(
                    temp=1,
                    order=pos,
                    counts=counts,
                    tokens=int((buf[:, :, -2] + 1).sum()),
                    outputs=buf.tolist(),
                    sha=hashlib.sha256(buf.tobytes()).hexdigest(),
                )
                rows.append(r)
            for h in saved.values():
                assert np.array_equal(h[:, 0, :, :67], saved["prune"][:, 0, :, :67])
            if reverse:
                with np.load(out / f"{family}_{i}_{j}.npz") as old:
                    for k, h in saved.items():
                        assert np.array_equal(h[..., 66:73], old[k][..., 66:73])
            else:
                np.savez_compressed(out / f"{family}_{i}_{j}.npz", **saved)
            cool()
            locked.append(replay(a, ix, seed, order))
        with dest.open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(batch=i, ix=ix, cap=cap, rows=rows, locked=locked),
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
        print(
            family,
            "complete",
            i + 1,
            12,
            round(time.perf_counter() - start),
            readtemp(),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
