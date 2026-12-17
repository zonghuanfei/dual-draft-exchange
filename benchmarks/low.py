import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
"""Four new seeds for the exact T=.3 depth-five matched comparison on the original subset."""
from bench import *


def make_stable():
    src = (code / "paths.cu").read_text()
    for a, b in [
        ("m==3||m==4||m==6||m==7;", "m==3||m==4||m==6||m==7||m==8;"),
        ("if(m==3||m==4){", "if(m==3||m==4||m==8){"),
        ("m==1||m==2||m==4||m==6;", "m==1||m==2||m==4||m==6||m==8;"),
        (
            "if(qmax>.999999)q=(1.-1.e-6)*q+1.e-6/32.;",
            """if(qmax>.999999){
        if(m==8){
            Real rem=reduce(idx()==0?0.:q);
            q=idx()==0?1.-1.e-6:q*(1.e-6/rem);
        }else q=(1.-1.e-6)*q+1.e-6/32.;
    }""",
        ),
    ]:
        assert a in src
        src = src.replace(a, b)
    (code / "stable.cu").write_text(src)
    modes.append("tail")


def main():
    torch.manual_seed(54588)
    rng = random.Random(123774)
    make_stable()
    E = Engine("stable.cu", ("grow", "walk"))
    A = Net("135M", 4096)
    B = Net("1.7B", 4096)
    inputs = json.loads((root / "inputs/bench.json").read_text("utf8"))
    rows = json.loads((out / "sens_5_3.json").read_text())
    batches = [(r["ix"], r["cap"]) for r in rows if r["method"] == "univer"]
    assert len(set(i for ix, _ in batches for i in ix)) == 48
    prev = None
    logs = json.loads((out / "low.json").read_text()) if (out / "low.json").exists() else []
    assert len(logs) % 12 == 0
    proof = []
    for bi, (ix, cap) in enumerate(batches):
        orders = [[2, 4, 8], [4, 8, 2], [8, 2, 4], rng.sample([2, 4, 8], 3)]
        rng.shuffle(orders)
        if bi < len(logs) // 12:
            continue
        cool()
        fresh = prev != (len(ix), cap)
        if fresh:
            if prev:
                del a
                gc.collect()
                torch.cuda.empty_cache()
            temp = torch.tensor(0.3, dtype=torch.float32, device="cuda")
            a = Batch(E, A, B, len(ix), cap, 5, 12, temp)
            prev = (len(ix), cap)
        a.prefill([inputs[i]["tokens"] for i in ix])
        if fresh:
            a.run(2, 12387, ix, 2)
        for seed, order in zip([183011, 326031, 792593, 859015], orders):
            cool()
            for m in order:
                info, x = a.run(m, seed, ix)
                info.update(temp=0.3, batch=bi, outputs=x.tolist())
                logs.append(info)
                if seed == 183011 and (bi == 0 or bi == len(batches) - 1):
                    proof.append(
                        (
                            dict(
                                m=info["method"],
                                seed=seed + ix[0],
                                R=12,
                                nt=int(12 + x[0, :, -2].sum()),
                                index=ix[0],
                            ),
                            a.hist[0, :12].cpu().numpy().copy(),
                            x[0],
                        )
                    )
        dump("low", logs)
        print(bi + 1, len(batches), len(ix), flush=True)
    if proof:
        dump("low_audit", [x[0] for x in proof])
        np.savez(out / "low_audit.npz", hist=[x[1] for x in proof], streams=[x[2] for x in proof])


if __name__ == "__main__":
    with torch.inference_mode():
        main()
