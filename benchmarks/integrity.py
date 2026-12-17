"""Checks for accidental batch interference and cached context drift.
Two unrelated contexts overwrite the neighboring batch slot. The reference request
must generate identical tokens with the same seed in this fixed shape.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import *


class Inspect(Batch):
    def step(self):
        launch = self.e.launch

        def hook(k, arg, grid, b):
            if k == "walk":
                self.pred = arg[2]
            return launch(k, arg, grid, b)

        self.e.launch = hook
        super().step()
        self.e.launch = launch


def main():
    torch.manual_seed(314)
    E = Engine("paths.cu", ("grow", "walk"))
    A = Net("135M", 3680)
    B = Net("1.7B", 3680)
    src = json.loads((root / "inputs/bench.json").read_text("utf8"))
    test = [(0, 10), (107, 211), (203, 171), (288, 371), (327, 412), (431, 466)]
    records = []
    a = Inspect(E, A, B, 2, 1824, 3, 12, 1.0)
    for i, j in test:
        cool()
        a.prefill([src[i]["tokens"], src[j]["tokens"]])
        for m in [2, 3, 4]:
            info, x = a.run(m, 71178, [i, j])
            if m == 2:
                x0 = x[0].copy()
            if m == 4:
                last = x[0].copy()
        _, x = a.run(2, 71178, [i, j])
        assert np.array_equal(x0, x[0]), ("cache", i)
        a.prefill([src[i]["tokens"], src[(j + 59) % 480]["tokens"]])
        _, x = a.run(4, 71178, [i, (j + 59) % 480])
        different_shape_equal = bool(np.array_equal(last, x[0]))
        targetlen = src[j]["length"]
        other = src[(j + 59) % 480]["tokens"]
        same_len = (other * ((targetlen + len(other) - 1) // len(other)))[:targetlen]
        assert same_len != src[j]["tokens"]
        a.prefill([src[i]["tokens"], same_len])
        _, x = a.run(4, 71178, [i, (j + 59) % 480])
        print(
            "padded comparison",
            i,
            "changed_shape",
            different_shape_equal,
            "same_shape",
            np.array_equal(last, x[0]),
            flush=True,
        )
        assert np.array_equal(last, x[0]), ("neighbor_same_shape", i)
        # Capture reference root and accepted nodes in their actual decode positions.
        a.stream.fill_(-1)
        a.hist.zero_()
        a.z.copy_(a.init)
        a.z[:, 4] = 4
        states = []
        for t in range(12):
            a.g.replay()
            states.append((a.pred[0].clone(), a.logits[0].clone(), a.z[0].clone()))
        cuda = states
        metrics = [[], []]
        seq = src[i]["tokens"].copy()
        pos = []
        path = a.stream[0, :12].cpu().numpy()
        assert np.array_equal(path, last)
        for t, row in enumerate(path):
            h = int(row[-2])
            idx = len(seq) - 1
            assert idx == row[-1]
            pr, dr, st = cuda[t]
            for dep in range(h + 1):
                node = 0 if dep == 0 else int(st[4 + dep])
                pos.append(idx + dep)
                metrics[0].append(pr[node])
                if dep < 3:
                    metrics[1].append((idx + dep, dr[node]))
            seq.extend(row[: h + 1].tolist())

        def full(model, points, logged):
            ids = torch.tensor(seq[:-1], device="cuda")[None]
            model.kv.zero_()
            # Fresh causal chunking with no other request, no branch slots.
            result = []
            for j in range(0, ids.shape[1], 192):
                token = ids[:, j : j + 192]
                r = ar(j, j + token.shape[1])[None]
                result.append(model.forward(token, r, r, ar(1824) <= r[:, :, None])[0])
            ref = torch.cat(result)[points]
            z = torch.stack(logged)
            same = ref[:, :32, None] == z[:, None, :32]
            mass = (
                same
                * torch.minimum(ref[:, 32:].softmax(1)[:, :, None], z[:, 32:].softmax(1)[:, None])
            ).sum((1, 2))
            tv = (1.0 - mass).clamp_min(0.0).cpu().numpy()
            return [len(tv), float(tv.mean()), float(tv.max())]

        tp = full(B, pos, metrics[0])
        x, y = zip(*metrics[1])
        dp = full(A, list(x), y)
        records.append(
            dict(
                i=i,
                group=src[i]["group"],
                length=src[i]["length"],
                cache_and_neighbor=True,
                changed_length_equal=different_shape_equal,
                first_length=targetlen,
                other_length=len(other),
                target=tp,
                draft=dp,
            )
        )
        dump("integrity", records)
        print(i, src[i]["group"], tp, dp)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
