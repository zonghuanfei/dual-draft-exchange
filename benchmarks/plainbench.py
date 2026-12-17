import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
"""Target only. Same length buckets and prompt text as spec. Fixed 48 steps per request.
No prefill, warm-up or first capture in synchronized decode timing.
"""
from bench import *


class AR:
    def __init__(self, B, nb, cap):
        self.B = B
        self.nb = nb
        self.axis = ar(cap)
        self.shift = ar(nb)[:, None] * cap
        self.pos = zeros((nb, 1))
        self.token = zeros((nb, 1))
        self.it = zeros(1)
        self.u = zeros((nb, 48), torch.float64)
        self.log = zeros((nb, 48))
        self.g = graph(self.step, 1)

    def step(self):
        p = self.pos
        y = self.B.forward(self.token, p, p + self.shift, (self.axis <= p)[:, None, :])[:, 0]
        q = y[:, 32:].double().softmax(1)
        rn = self.u.index_select(1, self.it)
        ix = (q.cumsum(1) <= rn).sum(1, keepdim=True).clamp_max_(31)
        self.token.copy_(y[:, :32].gather(1, ix))
        self.log.index_copy_(1, self.it, self.token)
        self.pos.add_(1)
        self.it.add_(1)

    def prefill(self, prompts):
        self.start = torch.tensor([[len(x) - 1] for x in prompts], device="cuda")
        self.first = torch.tensor([[x[-1]] for x in prompts], device="cuda")
        M = int(self.start.max())
        assert M + 48 < self.axis.numel()
        xx = zeros((self.nb, M))
        for i, x in enumerate(prompts):
            xx[i, : len(x) - 1] = torch.tensor(x[:-1], device="cuda")
        self.B.kv.zero_()
        w = max(8, 768 // self.nb)
        for j in range(0, M, w):
            r = ar(j, min(j + w, M)).expand(self.nb, -1)
            self.B.forward(
                xx[:, j : j + w], r, r + self.shift, self.axis <= r[:, :, None], "prefill"
            )

    def run(self, ix, seed, R=48):
        self.it.zero_()
        self.pos.copy_(self.start)
        self.token.copy_(self.first)
        self.u.copy_(
            torch.from_numpy(np.stack([np.random.default_rng(seed + i).random(48) for i in ix]))
        )
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t = time.perf_counter()
        a.record()
        for k in range(R):
            self.g.replay()
        b.record()
        b.synchronize()
        wall = 1000 * (time.perf_counter() - t)
        assert self.it.item() == R and torch.all(self.pos == self.start + R)
        return dict(
            ix=ix,
            seed=seed,
            R=R,
            n=len(ix),
            wall=wall,
            gpu=a.elapsed_time(b),
            outputs=self.log[:, :R].cpu().tolist(),
        )


def main():
    source = json.loads((root / "inputs/bench.json").read_text("utf8"))
    batches = list(groups(list(range(480)), 3, 16, 4224, source))
    rows = json.loads((out / "plain.json").read_text()) if (out / "plain.json").exists() else []
    assert len(rows) % 3 == 0
    last = None
    B = Net("1.7B", 4224)
    A = Net("135M", 4224)
    for bi, (ix, cap) in enumerate(batches):
        if bi < len(rows) // 3:
            assert rows[3 * bi]["ix"] == ix
            continue
        cool()
        fresh = last != (len(ix), cap)
        if fresh:
            if last:
                del a
                gc.collect()
                torch.cuda.empty_cache()
            a = AR(B, len(ix), cap)
            last = len(ix), cap
        a.prefill([source[i]["tokens"] for i in ix])
        if fresh:
            a.run(ix, 12951, 3)
        for seed in [450043, 672817, 981361]:
            r = a.run(ix, seed)
            r.update(batch=bi, cap=cap)
            rows.append(r)
        # Outside the timed intervals, record both top-32 lists for identical initial prompts.
        sa = B.forward(a.first, a.start, a.start + a.shift, (a.axis <= a.start)[:, None, :])[:, 0]
        A.kv.zero_()
        prompts = [source[i]["tokens"] for i in ix]
        M = int(a.start.max())
        xx = zeros((len(ix), M))
        for j, x in enumerate(prompts):
            xx[j, : len(x) - 1] = torch.tensor(x[:-1], device="cuda")
        w = max(8, 768 // len(ix))
        for j in range(0, M, w):
            p = ar(j, min(j + w, M)).expand(len(ix), -1)
            A.forward(xx[:, j : j + w], p, p + a.shift, a.axis <= p[:, :, None], "prefill")
        sq = A.forward(a.first, a.start, a.start + a.shift, (a.axis <= a.start)[:, None, :])[:, 0]
        rows[-3].update(draft=sq.cpu().tolist(), target=sa.cpu().tolist())
        dump("plain", rows)
        print(bi + 1, len(batches), len(ix), round(r["wall"], 2), flush=True)
    print("Target-only", 1000 * sum(r["R"] * r["n"] for r in rows) / sum(r["wall"] for r in rows))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
