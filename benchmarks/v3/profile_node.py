from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_v3
from measure import timer
from engine import *


def safe():
    cool()


def build_new():
    s = (
        (code / "frozen_control.cu")
        .read_text()
        .split("// Balanced tree, breadth-first")[0]
    )
    s = s.replace("method==5||method==6", "method>=5").replace(
        "method==1?pava", "(method==1||method==7)?pava"
    )
    s = s.replace(
        "if(method==0||method==5){",
        """if(method==9){
        Real lost=lane(pmax(pos(Y)),31);
        Real donors=psum(pos(excess));
        U=pos(donors-lost);
        Real unused=fmin(donors,lost);
        R=psum(pos(-excess));
        Real missing=pos(R-lane(U,31));
        rem=unused-prev(unused)-(missing-prev(missing));
    }else if(method==0||method==5){""",
    )
    (code / "nodes.cu").write_text(s + "\n" + (code / "solve_kernel.cuh").read_text())


@torch.inference_mode()
def main():
    safe()
    build_new()
    ar = np.load(Path.cwd() / "node_reference.npz")
    raw = ar["in0"]
    names = ["scan5", "iso7", "hull8", "min9"]
    sol = Engine("nodes.cu", names)
    x = torch.tensor(raw, device="cuda")
    y = torch.zeros((len(raw), 35), dtype=torch.float64, device="cuda")
    data = {}
    err = {}
    for k in names:
        y.fill_(float("nan"))
        sol.launch(k, [x, y], len(raw), 32)
        v = y.cpu().numpy()
        delta = abs(v - ar[k][:, :35])
        print(
            k,
            delta.max(),
            np.unravel_index(np.argmax(delta), delta.shape),
            int((delta.max(1) > 1.0e-8).sum()),
            flush=True,
        )
        err[k] = float(delta.max())
        if not err[k] < 1.0e-8:
            np.save(out / ("mismatch_" + k + ".npy"), v)
    rng = np.random.default_rng(27677)
    for b in (1, 8, 32, 256, len(raw)):
        safe()
        rec = {n: [] for n in names}
        seen = []
        it = 64 if b <= 32 else 16 if b <= 256 else 4
        for i in range(12):
            if i % 2 == 0:
                ix = rng.permutation(len(raw))[:b]
                subset = x[ix].contiguous()
                order = list(rng.permutation(names))
            else:
                order = order[::-1]
            for k in order:

                def fn():
                    sol.launch(k, [subset, y], b, 32)

                tt = timer(fn, it, 7)
                rec[k].append(tt)
            seen.append(order)
        print(
            "count",
            b,
            "in us",
            {
                n: round(float(np.median(np.median(t, axis=1)) * 1000), 3)
                for n, t in rec.items()
            },
            readtemp(),
            flush=True,
        )
        data[b] = dict(times=rec, order=seen)
    dump("gpu_nodes", dict(data=data, maxerr=err))
    assert max(err.values()) < 1.0e-8


if __name__ == "__main__":
    main()
