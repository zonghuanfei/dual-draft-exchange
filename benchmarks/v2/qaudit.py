import sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from engine import *
from qnet import Net
import torch.nn.functional as F


@torch.inference_mode()
def check_model(size):
    from transformers import AutoModelForCausalLM

    data = json.loads((root / "inputs/qinput.json").read_text())
    x = torch.tensor(
        [data[i]["tokens"][:36] for i in (1, 90, 161, 249, 321, 410)], device="cuda"
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(root / "models" / size),
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    y = model(input_ids=x, use_cache=False).logits.float().clone()
    del model
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    b, t = x.shape
    cap = t + 8
    A = Net(size, b * cap)
    rng = torch.arange(t, device="cuda")[None].expand(b, t)
    sh = torch.arange(b, device="cuda")[:, None] * cap

    def call(z, inds):
        return A.forward(
            z, inds, inds + sh, torch.arange(cap, device="cuda") <= inds[:, :, None], "check"
        ).view(b, -1, y.shape[-1])

    v = call(x, rng)
    A.kv.zero_()
    p = call(x[:, :-1], rng[:, :-1])
    res = call(x[:, -1:], rng[:, -1:])

    def cmp(u, w):
        a = u.flatten(0, 1)
        c = w.flatten(0, 1)
        top = a.topk(32).indices
        ref = c.topk(32).indices
        k = (top[:, :, None] == ref[:, None, :]).any(-1).float().mean().item()
        return dict(
            n=len(a),
            cos=F.cosine_similarity(a, c).mean().item(),
            top1=(top[:, 0] == ref[:, 0]).sum().item(),
            overlap32=k,
            tv=0.5 * (a.softmax(-1) - c.softmax(-1)).abs().sum(1).mean().item(),
        )

    stats = {"model": size, "full": cmp(v, y), "with_cache": cmp(res, y[:, -1:])}
    print(stats, flush=True)
    dump("check_" + size, stats)
    assert (
        stats["full"]["cos"] > 0.995
        and stats["full"]["overlap32"] > 0.87
        and stats["with_cache"]["cos"] > 0.995
    )


if __name__ == "__main__":
    for s in ("0.5B", "1.5B"):
        cool()
        check_model(s)
        torch.cuda.empty_cache()
