from bench import *


class Tuned(Batch):
    reuse = False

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
            3,
            write.flatten(),
            B.kv.index_select(3, (z[:, 5 : 5 + L] + C + self.shift).flatten()),
        )
        if self.reuse:
            # Keep the first h-1 accepted draft caches, always recompute the possible leaf.
            take = ar(L - 1)
            aw = torch.where(take < h - 1, pos - h + take, C + N + take) + self.shift
            A.kv.index_copy_(
                3,
                aw.flatten(),
                A.kv.index_select(3, (z[:, 5 : 5 + L - 1] + C + self.shift).flatten()),
            )
        span = 1 if self.reuse else L
        r = ar(-span, 1)
        rot = pos + r
        wr = torch.where(r >= -h, rot, C + N + L + r) + self.shift
        self.logits[:, :1].copy_(
            A.forward(
                z[:, 5 + 2 * L - span : 6 + 2 * L],
                rot,
                wr,
                self.axis <= rot[:, :, None],
                "draft",
            )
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
        self.saved = pred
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
