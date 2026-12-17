"""Time only the choice stage on identical trees, outside the request timer."""

import random
from measure import timer, stat
from bench import modes
import numpy as np


def sample_walk(a, ix, seed):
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

    out = {}
    choices = [4, 12, 13, 14, 15]
    random.Random(seed + ix[0]).shuffle(choices)
    for m in choices:
        a.hist.zero_()
        a.stream.fill_(-1)
        orig = a.init.clone()
        orig[:, 4] = m
        times = timer(step, 32, 5)
        if m in (4, 12):
            check = a.stream[:, :1].cpu().numpy()
            assert np.array_equal(buf, check), (m, ix, seed, buf.tolist(), check.tolist())
        counts, h = stat(a, 1)
        out[modes[m]] = dict(ms=times, count=counts)
    return out
