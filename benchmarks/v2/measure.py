import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import *
from tuned import Tuned
import fastnet
from router import generate
from proof_check import route as cpu_route
import itertools


def environment():
    torch.manual_seed(117987)
    E = Engine(generate(code, modes), ("grow", "walk"))
    v = Engine("fuse.cu", ("rot", "rms", "gate"))
    A, B = [fastnet.Net(s, 4096) for s in ["135M", "1.7B"]]
    A.fused = B.fused = v
    src = json.loads((root / "inputs/bench.json").read_text("utf8"))
    return E, A, B, src


def configure(E, A, B, n, c, D, R, level, reuse):
    A.level = B.level = level
    Tuned.reuse = reuse
    return Tuned(E, A, B, n, c, D, R, torch.tensor(1.0, device="cuda"))


def stat(a, n):
    rows = a.hist[:, :n].cpu().numpy()
    assert np.isfinite(rows).all()
    m = rows[:, :, :, 72]
    x = rows[:, :, :, 67:69]
    assert np.min(x) > -1e-9 and np.max(x.sum(-1)) < 1 + 1e-9
    stats = {
        k: int(np.sum(m == v))
        for k, v in zip(["skipped", "exchange", "direct", "saturated"], [-1, 0, 1, 2])
    }
    assert sum(stats.values()) == m.size
    return stats, rows


def audit_hist(h):
    # Independent check at nodes taking a certificate, no solver needed.
    err = 0.0
    count = 0
    for v in h.reshape(-1, 80):
        if v[72] < 1:
            continue
        q = v[:32]
        p = v[32:64]
        u = v[66]
        a, b = map(int, v[64:66])
        r = cpu_route(q, p, u)
        if r is None:
            raise RuntimeError("GPU certificate differed from dense CPU law")
        typ, mat, w, rem = r
        assert typ == int(v[72])
        err = max(
            err,
            abs(w[a, b] - v[67]),
            abs(w[b, a] - v[68]),
            abs(rem.sum() + u * (1 - p.sum()) - v[70]),
        )
        count += 1
    assert err < 1e-8, (err, count)
    return dict(count=count, maxerr=err)


def timer(fn, reps=8, it=5):
    g = graph(fn, reps)
    g.replay()
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(it + 1)]
    marks[0].record()
    for j in range(it):
        g.replay()
        marks[j + 1].record()
    marks[-1].synchronize()
    return [a.elapsed_time(b) / reps for a, b in zip(marks, marks[1:])]


def micro(a, ix, prompts):
    a.prefill(prompts)
    s = {}
    for mode in (4, 12, 13, 14, 15):
        _, o = a.run(mode, 69871, ix, 1)
        assert np.all(o[:, :, :-2] < a.B.emb.size(0))
        orig = a.init.clone()
        orig[:, 4] = mode

        def one():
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

        tm = timer(one, 64, 9)
        assert np.array_equal(o, a.stream[:, :1].cpu().numpy())
        s[modes[mode]] = tm
    return s


def split(a, ix, prompts):
    a.prefill(prompts)
    D = a.L
    N = a.N
    C = a.C
    a.run(4, 559977, ix, 1)
    t = a.init[:, :1]
    ixB = torch.cat([t, ar(C + 1, C + N).expand(a.nb, -1)], 1) + a.shift

    def target():
        a.B.forward(a.words, t + a.lv, ixB, a.mask)

    w = timer(target, 2, 4)

    def dr():
        for j in range(3):
            if j == 0:
                r = ar(-3, 1)
                a.A.forward(
                    a.z[:, 8:12], t + r, t + r + a.shift, a.axis <= (t + r)[:, :, None], "draft"
                )
            else:
                off = 2**j - 1
                cnt = 2**j
                u = slice(off, off + cnt)
                a.A.forward(
                    a.words[:, u],
                    (t + j).expand(a.nb, cnt),
                    ar(C + off, C + off + cnt) + a.shift,
                    a.mask[:, u],
                )

    y = timer(dr, 2, 4)
    return dict(draft=y, target=w)


def checknet(A, ix, prompts):
    ts = torch.tensor([v[:8] for v in prompts], device="cuda")
    t = ar(8).expand(len(ix), -1)
    w = t + ar(len(ix))[:, None] * 64
    mask = ar(64) <= t[:, :, None]

    def f(level):
        A.level = level
        A.kv.zero_()
        v = A.forward(ts, t, w, mask, "check")
        return v.clone()

    y = f(0)
    info = {}
    for l in [1, 2]:
        z = f(l)
        tv = torch.abs(z.softmax(-1) - y.softmax(-1)).sum(-1) * 0.5
        info[l] = [
            float(tv.mean()),
            float(tv.max()),
            float((y.argmax(1) == z.argmax(1)).float().mean()),
        ]
        assert torch.isfinite(z).all().item() and info[l][0] < 0.03, info
    return info


@torch.inference_mode()
def main():
    E, A, B, src = environment()
    ix = [i for i, row in enumerate(src) if 9 <= row["length"] <= 85][:8]
    prompts = [src[i]["tokens"] for i in ix]
    info = {"ids": ix}
    for n, net in enumerate([A, B]):
        info["check" + str(n)] = checknet(net, ix, prompts)
        print("net", n, info["check" + str(n)], flush=True)
    dump("probe", info)
    for L in (3, 5):
        cool()
        a = configure(E, A, B, 8, 256, L, 12, 0, False)
        s = micro(a, ix, prompts)
        info["micro" + str(L)] = s
        print(
            "kernel us", L, {k: round(np.median(v) * 1e3, 3) for k, v in s.items()}, flush=True
        )
        a.prefill(prompts)
        for mode in (4, 12, 13, 14, 15):
            row, buf = a.run(mode, 551929, ix)
            if mode == 4:
                start = buf
            if mode == 12:
                assert np.array_equal(start, buf)
            d, h = stat(a, 12)
            v = audit_hist(h)
            info[f"check_{L}_{mode}"] = dict(stats=d, cpu=v)
            print("certificate", L, mode, d, v, flush=True)
        if L == 3:
            info["basecost"] = split(a, ix, prompts)
        del a
        gc.collect()
        torch.cuda.empty_cache()
        dump("probe", info)
    x = {}
    for level, reuse in ((0, False), (1, False), (2, False), (2, True)):
        cool()
        a = configure(E, A, B, 8, 256, 3, 12, level, reuse)
        a.prefill(prompts)
        a.run(4, 12692, ix, 2)
        key = f"{level}_{int(reuse)}"
        t = []
        for k in range(3):
            cool()
            row, buf = a.run(4, 951889 + k * 419259, ix)
            t.append(row["wall"] / 12)
            if k == 0:
                if not reuse and level == 0:
                    base = buf
                print(key, "matches", int(np.all(base == buf, axis=(1, 2)).sum()))
        x[key] = t
        if level == 2 and not reuse:
            info["fusedcost"] = split(a, ix, prompts)
        print("ms/cycle", key, t, flush=True)
        del a
        gc.collect()
        torch.cuda.empty_cache()
    info["system"] = x
    dump("probe", info)


if __name__ == "__main__":
    main()
