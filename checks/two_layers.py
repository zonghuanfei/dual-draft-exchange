"""Check a 2-layer decoder by enumerating *all* trees and integrating its random
decisions. When a step exits early, continue autoregressively to length three.
There is no comparison arm and no model call.
"""

from itertools import combinations, product
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dual_draft.path import PathPlan as Plan


def trials(q, k):
    sets = np.array(list(combinations(range(len(q)), k)))
    w = q[sets].prod(1)
    return list(zip(sets, w / w.sum()))


def verify(q, p, q2, p2, p3, k):
    # p, p2 include one possible outside token. Shapes cover unused branches too.
    t = len(p)
    law = p[:, None, None] * p2[:, :, None] * p3
    plan = Plan(q, p, k)
    result = np.zeros_like(law)
    total = 0
    worst = 0.0
    for S, mu in trials(q, k):
        root = plan.conditional(S)
        a = root[S]
        back = root.copy()
        back[S] = 0.0
        if back.sum() > 0:
            back /= back.sum()
        options = []
        m = 1.0
        for i, x in zip(S, a):
            # The later child runs only if all earlier children reject.
            prob = np.clip(x / m if m > 1e-14 else 0.0, 0.0, 1.0)
            sub = Plan(q2[i], np.r_[prob * p2[i], 1.0 - prob], k)
            opts = []
            for T, w in trials(q2[i], k):
                y = sub.conditional(T)
                opts.append((w, y))
            options.append(opts)
            m = max(0.0, m - x)
        for ts in product(*options):
            w = mu
            reach = 1.0
            r = np.zeros((t, t))
            for i, (z, out) in zip(S, ts):
                w *= z
                # Any accepted candidate supplies the third token from cached logits.
                # A correction supplies that same third token by ordinary decoding.
                r[i] += reach * out[:-1]
                reach *= out[-1]
            r += reach * back[:, None] * p2
            worst = max(worst, abs(r.sum() - 1))
            result += w * r[:, :, None] * p3
            total += 1
    assert abs(law - result).max() < 1e-11 and worst < 1e-10
    return total, float(abs(law - result).max()), float(worst)


def main():
    rng = np.random.default_rng(2026121802)
    output = {}
    for n, k, count in [(4, 2, 15), (4, 3, 20), (5, 4, 6)]:
        t = n + 1
        res = []
        for it in range(count):
            q = rng.dirichlet(np.ones(n))
            p = rng.dirichlet(np.ones(t))
            if it % 3 == 0:
                p[-1] = 0
                p /= p.sum()
            if it == 0:
                p[:-1] = q
            q2 = rng.dirichlet(np.ones(n), size=n)
            p2 = rng.dirichlet(np.ones(t), size=t)
            p3 = rng.dirichlet(np.ones(t), size=(t, t))
            res.append(verify(q, p, q2, p2, p3, k))
        output[k] = dict(
            inputs=count,
            trees=sum(r[0] for r in res),
            max_seq_error=max(r[1] for r in res),
            max_tree_norm_error=max(r[2] for r in res),
        )
    print(output)
    assert all(
        max(row["max_seq_error"], row["max_tree_norm_error"]) < 1e-10 for row in output.values()
    )


if __name__ == "__main__":
    main()
