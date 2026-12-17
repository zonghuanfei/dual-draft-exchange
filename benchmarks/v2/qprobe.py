from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import *
import qfastnet, qfusebuild


def qenv():
    torch.manual_seed(11985)
    E = Engine(generate(code, modes), ("grow", "walk"))
    v = Engine(qfusebuild.kernels(code), ("rot64", "rot128", "gate", "scale"))
    A, B = [qfastnet.Net(s, 4096) for s in ["0.5B", "1.5B"]]
    A.fused = B.fused = v
    src = json.loads((root / "inputs/qinput.json").read_text())
    return E, A, B, src


def check(A, tokens):
    nb = len(tokens)
    c = 128
    x = torch.tensor([u[:40] for u in tokens], device="cuda")
    # Keep different positions from each family of prompts.
    t = ar(40).expand(nb, -1)
    w = t + ar(nb)[:, None] * c
    mask = ar(c) <= t[:, :, None]
    out = {}
    for level in (0, 1, 2, 3, 4):
        A.level = level
        A.kv.zero_()
        y = A.forward(x, t, w, mask, "check")
        top = A.forward(x, t, w, mask)
        if level == 0:
            orig = y
            init = top
        diff = (orig.softmax(-1) - y.softmax(-1)).abs().sum(1) / 2
        assert torch.isfinite(y).all().item()
        out[level] = dict(
            full_n=len(y),
            tv=float(diff.mean()),
            tv_max=float(diff.max()),
            maxlogit=float((y - orig).abs().max()),
            top32_same=int((top == init).all(2).sum()),
        )
    return out


def headcost(A, b, l):
    h = torch.randn(b * l, A.width, device="cuda", dtype=torch.bfloat16) * 0.02

    def head1():
        return torch.nn.functional.linear(h, A.emb)

    def head2():
        return torch.topk(head1().float(), 32, dim=-1)

    def head3():
        return torch.topk(head1(), 32, dim=-1)

    return {
        m: timer(fn, 4, 5)
        for m, fn in [
            ("projection", head1),
            ("projection_fp32_topk", head2),
            ("projection_bf16_topk", head3),
        ]
    }


@torch.inference_mode()
def run():
    E, A, B, src = qenv()
    ix = [i for i, t in enumerate(src) if t["length"] >= 40 and t["length"] < 150][::17][:8]
    assert len(ix) == 8
    prompts = [src[i]["tokens"] for i in ix]
    info = {"ix": ix}
    for n, z in enumerate([A, B]):
        cool()
        v = check(z, prompts)
        print(n, v)
        info["check" + str(n)] = v
    dump("qprobe", info)
    for name, n in [("single", 1), ("batch", 8)]:
        costs = {}
        costs["head"] = headcost(B, n, 15)
        print("head", n, {k: round(np.median(v), 3) for k, v in costs["head"].items()})
        for l in (0, 1, 2, 3, 4):
            cool()
            a = configure(E, A, B, n, 256, 3, 12, l, False)
            a.prefill(prompts[:n])
            a.run(4, 15189, ix[:n], 2)
            if l == 0:
                costs["micro"] = micro(a, ix[:n], prompts[:n])
                costs["split"] = split(a, ix[:n], prompts[:n])
                a.prefill(prompts[:n])
            if l == 3:
                costs["accelerated"] = split(a, ix[:n], prompts[:n])
                a.prefill(prompts[:n])
            sample = []
            diff = []
            for k in range(3):
                cool()
                row, buf = a.run(4, 721339 + k * 1000, ix[:n])
                sample.append(row["wall"] / 12)
                stat(a, 12)
                if l == 0:
                    if k == 0:
                        first = []
                    first.append(buf)
                diff.append(int(np.all(buf == first[k], axis=(1, 2)).sum()))
            costs["level" + str(l)] = dict(ms=sample, match=diff)
            print(n, l, "ms", sample, "equal", diff, flush=True)
            del a
            gc.collect()
            torch.cuda.empty_cache()
        info[name] = costs
        dump("qprobe", info)


if __name__ == "__main__":
    run()
