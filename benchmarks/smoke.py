"""Compile the release kernels and compare one real GPU verification against the CPU law.
No model or dataset downloads. Run on the Windows/CUDA environment documented here.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dual_draft import build_plan
from bench import Engine, code, modes, zeros, torch, ar, np
from adapt import adaptive_kernel
from low import make_stable
from zero import prepare


def main():
    torch.manual_seed(33117)
    Engine("paths.cu", ("grow", "walk"))
    prepare()
    Engine("zero.cu", ("grow", "walk"))
    make_stable()
    Engine("stable.cu", ("grow", "walk"))
    modes.pop()
    E = Engine(adaptive_kernel(code, modes), ("grow", "walk"))
    nb = 64
    L, N = 1, 3
    z = zeros((nb, 24))
    z[:, 4] = torch.tensor([4, 6, 9, 10] * 16, device="cuda")
    noise = torch.rand((nb, 32, 256), device="cuda", dtype=torch.float64)
    logits = zeros((nb, N, 64), torch.float32)
    pred = torch.zeros_like(logits)
    for arr in (logits, pred):
        arr[:, :, :32] = ar(32)
        arr[:, :, 32:] = torch.randn(nb, N, 32, device="cuda").sort(descending=True).values
    words = zeros((nb, N))
    ids = zeros((nb, N), torch.int32)
    first = torch.full_like(ids, -1)
    score = zeros((nb, N), torch.float64)
    tree = zeros((nb, N, N), torch.bool)
    chosen = zeros(2, torch.int32)
    stream = zeros((nb, 32, 4))
    hist = zeros((nb, 32, 1, 80), torch.float64)
    E.launch(
        "grow", [z, logits, noise, words, ids, first, score, tree, chosen, 0, 1, 2, N, 1], nb, 32
    )
    E.launch("walk", [z, logits, pred, noise, words, ids, first, stream, hist, L, 2, 0], nb, 32)
    errors = []
    for i, row in enumerate(hist[:, 0, 0].cpu().tolist()):
        q, p = row[:32], row[32:64]
        a, b = map(int, row[64:66])
        assert a != b
        probs = build_plan(q, p, exchange=(i % 4 != 2)).conditional(a, b)
        errors.extend([abs(probs[a] - row[67]), abs(probs[b] - row[68])])
    print("Checked", nb, "pairs. Largest conditional error", max(errors))
    assert max(errors) < 1e-7


if __name__ == "__main__":
    with torch.inference_mode():
        main()
