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
