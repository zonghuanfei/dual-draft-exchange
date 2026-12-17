"""Isolated SDPA dispatch and time diagnostic, no model weights or token generation.
The logical query rows are not a per-SM tile measurement.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import *
from torch.nn import functional as F


def main():
    torch.manual_seed(908201)
    cases = []
    for h, k, steps in [
        (32, 32, [15, 63, 96, 127, 128, 129, 192, 255]),
        (9, 3, [4, 16]),
        (15, 5, [15]),
    ]:
        for n in steps:
            for b, cap in [(1, 1024), (4, 1024)] + ([(22, 192)] if n == 15 else []):
                cases.append((h, k, n, b, cap))
    rng = random.Random(1367)
    rng.shuffle(cases)
    rows = []
    for h, k, n, b, cap in cases:
        cool()
        q = (
            torch.randn((b, n, h, 64), device="cuda", dtype=torch.float16)
            .transpose(1, 2)
            .reshape(b, k, n * (h // k), 64)
        )
        a = torch.randn((2, k, 4224, 64), device="cuda", dtype=q.dtype)
        key, value = a[:, :, : b * cap].view(2, k, b, cap, 64).transpose(1, 2).unbind()
        mask = torch.zeros((b, 1, q.shape[-2], cap), device="cuda", dtype=q.dtype)
        mask[:, :, :, -32:] = -torch.inf

        def call():
            return F.scaled_dot_product_attention(q, key, value, attn_mask=mask)

        for _ in range(12):
            call()
        torch.cuda.synchronize()
        try:
            with torch.autograd.profiler.profile(use_cuda=False) as p:
                y = call()
                torch.cuda.synchronize()
            kernels = sorted(
                set(s.name for s in p.function_events if "attention" in s.name or "bmm" in s.name)
            )
        except Exception as ex:
            kernels = [str(ex)]
            y = call()
        assert y.isfinite().all().item()
        us = []
        for j in range(7):
            s, t = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for i in range(40):
                call()
            t.record()
            t.synchronize()
            us.append(s.elapsed_time(t) * 1000 / 40)
        r = dict(
            h=h,
            k=k,
            positions=n,
            B=b,
            cap=cap,
            q=list(q.shape),
            kv=list(key.shape),
            q_stride=list(q.stride()),
            mask=list(mask.shape),
            operators=kernels,
            gpu_us=us,
            median_us=float(np.median(us)),
        )
        rows.append(r)
        print(h, k, n, b, round(r["median_us"], 3), kernels)
    dump("sdpa_shapes", rows)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
