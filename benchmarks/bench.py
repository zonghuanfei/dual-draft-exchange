"""Batched, first-turn Spec-Bench measurements. Each request owns disjoint KV slots."""

import sys, time, gc, random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import *
from net import Net
from timewarp import graph

modes = ["greedy", "traversal", "univer", "ours", "hybrid", "rrsw", "hybrid_raw", "ours_raw"]


def ar(*args):
    return torch.arange(*args, device="cuda")


def zeros(shape, dtype=torch.long):
    return torch.zeros(shape, device="cuda", dtype=dtype)


class Batch:
    def __init__(self, eng, A, B, nb, cap, L, R, temperature):
        self.e = eng
        self.A = A
        self.B = B
        self.nb = nb
        self.cap = cap
        self.L = L
        self.R = R
        self.N = N = (1 << (L + 1)) - 1
        self.C = cap - N - L - 1
        self.T = temperature
        assert cap * nb <= B.kv.size(3) and R <= 32 and L <= 5
        self.z = zeros((nb, 24))
        self.z[:, 0] = 12
        self.noise = torch.rand((nb, 32, 256), device="cuda", dtype=torch.float64)
        self.first = zeros((nb, N), torch.int32)
        self.score = zeros((nb, N), torch.float64)
        self.id = zeros((nb, N), torch.int32)
        self.tree = zeros((nb, N, N), torch.bool)
        self.chosen = zeros(2, torch.int32)
        self.words = zeros((nb, N))
        self.stream = zeros((nb, 32, L + 3))
        self.logits = zeros((nb, N, 64), torch.float32)
        self.hist = zeros((nb, 32, 2**L - 1, 80), torch.float64)
        self.lv = torch.tensor([int(np.log2(j + 1)) for j in range(N)], device="cuda")
        self.mask = zeros((nb, N, cap), torch.bool)
        self.axis = ar(cap)
        self.shift = ar(nb)[:, None] * cap
        self.g = graph(self.step, 1)

    def step(self):
        L, N, C, nb = self.L, self.N, self.C, self.nb
        z = self.z
        pos = z[:, :1]
        h = z[:, 3:4]
        A = self.A
        B = self.B
        self.first.fill_(-1)
        self.words[:, :1].copy_(z[:, 1:2])
        j = ar(L)
        write = torch.where(j < h, pos - h + j, C + N + j) + self.shift
        B.kv.index_copy_(
            3, write.flatten(), B.kv.index_select(3, (z[:, 5 : 5 + L] + C + self.shift).flatten())
        )
        r = ar(-L, 1)
        rot = pos + r
        wr = torch.where(r >= -h, rot, C + N + L + r) + self.shift
        self.logits[:, :1].copy_(
            A.forward(z[:, 5 + L : 6 + 2 * L], rot, wr, self.axis <= rot[:, :, None], "draft")
        )
        self.mask.copy_((self.axis <= pos)[:, None].expand(nb, N, -1))
        self.mask[:, :, C : C + N].copy_(self.tree)
        prev = 0
        start = 1
        for t in range(1, L + 1):
            groups = 2 ** (t - 1)
            self.logits[:, prev:start, 32:].div_(self.T)
            self.e.launch(
                "grow",
                [
                    z,
                    self.logits,
                    self.noise,
                    self.words,
                    self.id,
                    self.first,
                    self.score,
                    self.tree,
                    self.chosen,
                    prev,
                    start,
                    2,
                    N,
                    groups,
                ],
                groups * nb,
                32,
            )
            prev = start
            num = groups * 2
            start += num
            s = slice(prev, start)
            self.mask[:, s, C : C + N].copy_(self.tree[:, s])
            if t < L:
                self.logits[:, s].copy_(
                    A.forward(
                        self.words[:, s],
                        (pos + t).expand(nb, num),
                        ar(C + prev, C + start) + self.shift,
                        self.mask[:, s],
                    )
                )
        pred = B.forward(
            self.words,
            pos + self.lv,
            torch.cat([pos, ar(C + 1, C + N).expand(nb, -1)], 1) + self.shift,
            self.mask,
        )
        pred[:, :, 32:].div_(self.T)
        self.e.launch(
            "walk",
            [
                z,
                self.logits,
                pred,
                self.noise,
                self.words,
                self.id,
                self.first,
                self.stream,
                self.hist,
                L,
                2,
                0,
            ],
            nb,
            32,
        )

    def prefill(self, inputs):
        lengths = torch.tensor([len(x) - 1 for x in inputs], device="cuda")
        assert (
            min(map(len, inputs)) > self.L
            and max(map(len, inputs)) + self.R * (1 + self.L) <= self.C
        )
        self.init = zeros((len(inputs), 24))
        self.init[:, 0] = lengths
        self.init[:, 1] = self.init[:, 5 + 2 * self.L] = torch.tensor(
            [x[-1] for x in inputs], device="cuda"
        )
        M = int(lengths.max())
        x = zeros((len(inputs), M))
        for i, toks in enumerate(inputs):
            x[i, : len(toks) - 1] = torch.tensor(toks[:-1], device="cuda")
        for model in [self.A, self.B]:
            model.kv.zero_()
            # Causal chunking keeps prefill memory below device budget. Right padding is masked in decoding.
            w = max(8, 768 // len(inputs))
            for j in range(0, M, w):
                r = ar(j, min(j + w, M)).expand(self.nb, -1)
                model.forward(
                    x[:, j : j + w], r, r + self.shift, self.axis <= r[:, :, None], "prefill"
                )

    def run(self, m, seed, ix, rounds=None):
        R = rounds or self.R
        L = self.L
        noise = np.stack([np.random.default_rng(seed + int(i)).random((32, 256)) for i in ix])
        self.noise.copy_(torch.from_numpy(noise))
        self.stream.fill_(-1)
        self.hist.zero_()
        self.z.copy_(self.init)
        self.z[:, 4] = m
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t = time.perf_counter()
        a.record()
        for _ in range(R):
            self.g.replay()
        b.record()
        b.synchronize()
        wall = (time.perf_counter() - t) * 1000
        streams = self.stream[:, :R].cpu().numpy().copy()
        H = streams[:, :, -2]
        assert np.min(H) >= 0 and np.max(H) <= L
        start = self.init[:, 0].cpu().numpy()
        assert np.array_equal(streams[:, :, -1], start[:, None] + np.arange(R) + H.cumsum(1) - H)
        assert np.array_equal(self.z[:, 0].cpu().numpy(), start + R + H.sum(1))
        h = self.hist[:, :R]
        if not torch.isfinite(h).all().item():
            raise FloatingPointError("non-finite internal probabilities, invalidate this run")
        assert not (h[:, :, :, 64] == h[:, :, :, 65]).any().item()
        return (
            dict(
                method=modes[m],
                seed=seed,
                ix=ix,
                wall=wall,
                gpu=a.elapsed_time(b),
                R=R,
                L=L,
                temp=self.T,
                cap=self.cap,
                n=len(ix),
            ),
            streams,
        )


def groups(ids, L, R, budget, source):
    buf = []
    prev = 0
    for i in sorted(ids, key=lambda i: source[i]["length"]):
        minimum = source[i]["length"] + (L + 1) * R + 2 ** (L + 1) + L + 1
        cap = next(
            v
            for v in [192, 256, 320, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048]
            if v >= minimum
        )
        if buf and (prev != cap or len(buf) >= min(24, budget // cap)):
            yield buf, prev
            buf = []
        buf.append(i)
        prev = cap
    if buf:
        yield buf, prev


def main(tag, L, R, T, ns, arms, limit, budget):
    torch.manual_seed(33811)
    rng = random.Random(17123)
    E = Engine("paths.cu", ("grow", "walk"))
    A = Net("135M", budget)
    B = Net("1.7B", budget)
    source = json.loads((root / "inputs/bench.json").read_text("utf8"))
    if limit == 0:
        ids = list(range(len(source)))
    elif limit == -1:
        ids = [
            min(range(480), key=lambda i: abs(source[i]["length"] - s))
            for s in [
                10,
                15,
                16,
                22,
                25,
                34,
                35,
                40,
                41,
                42,
                44,
                50,
                690,
                691,
                708,
                730,
                1271,
                1568,
            ]
        ]
    else:
        ids = [j * 80 + k for j in range(6) for k in rng.sample(range(80), limit)]
    batches = list(groups(ids, L, R, budget, source))
    print(
        "batches",
        len(batches),
        len(ids),
        "usedMB",
        torch.cuda.memory_allocated() // 2**20,
        flush=True,
    )
    prev = None
    rows = []
    records = []
    proof = []
    start = time.time()
    if (out / (tag + ".npy")).exists() and (out / (tag + ".json")).exists():
        prior = json.loads((out / (tag + ".json")).read_text())
        streams = np.load(out / (tag + ".npy"))
        complete = len(streams)
        for entry in prior:
            if entry["offset"] + entry["n"] <= complete:
                rows.append(entry)
        assert (
            len(rows) % (ns * len(arms)) == 0 and rows[-1]["offset"] + rows[-1]["n"] == complete
        )
        assert all(r["R"] == R and r["L"] == L and r["temp"] == T for r in rows)
        records = list(streams)
    done = len(rows) // (ns * len(arms))
    print("complete batches", done, "of", len(batches))
    for bi, (ix, cap) in enumerate(batches):
        if bi < done:
            for si in range(ns):
                order = list(map(int, arms))
                rng.shuffle(order)
                k = (bi * ns + si) * len(order)
                assert all(
                    rows[k + j]["ix"] == ix and rows[k + j]["method"] == modes[m]
                    for j, m in enumerate(order)
                )
            continue
        cool()
        shape = len(ix), cap
        fresh = prev != shape
        if fresh:
            if prev:
                del a
                gc.collect()
                torch.cuda.empty_cache()
            a = Batch(E, A, B, len(ix), cap, L, R, T)
            prev = shape
        a.prefill([source[i]["tokens"] for i in ix])
        if fresh:
            a.run(int(arms[0]), 12951, ix, min(2, R))
        for si in range(ns):
            seed = [450043, 672817, 981361][si]
            order = list(map(int, arms))
            rng.shuffle(order)
            for j, m in enumerate(order):
                if j == 3:
                    cool()
                info, x = a.run(m, seed, ix)
                info["offset"] = len(records)
                info["batch"] = bi
                records.extend(x)
                rows.append(info)
                if si == 0 and (bi == done or bi == len(batches) - 1):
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
        dump(tag, rows)
        scratch = out / (tag + "_next.npy")
        np.save(scratch, np.array(records, dtype=np.int32))
        scratch.replace(out / (tag + ".npy"))
        print(
            bi + 1,
            shape,
            round(time.time() - start, 1),
            round(torch.cuda.max_memory_allocated() / 2**20),
            [(k["method"], round(k["wall"] / R, 2)) for k in rows[-len(arms) :]],
            flush=True,
        )
    dump(tag + "_audit", [x[0] for x in proof])
    np.savez(
        out / (tag + "_audit.npz"), hist=[x[1] for x in proof], streams=[x[2] for x in proof]
    )


if __name__ == "__main__":
    s = sys.argv
    with torch.inference_mode():
        main(s[1], int(s[2]), int(s[3]), float(s[4]), int(s[5]), s[6], int(s[7]), int(s[8]))
