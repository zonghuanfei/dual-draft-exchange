"""Run from the repository root with python -m examples.three_tokens."""

from itertools import permutations
from dual_draft import build_plan

for enabled in (False, True):
    v = build_plan([1, 1, 1], [1, 1, 1], exchange=enabled)
    law, hit = [0.0] * 3, 0.0
    for a, b in permutations(range(3), 2):
        row = v.conditional(a, b)
        hit += (row[a] + row[b]) / 6
        for i in range(3):
            law[i] += row[i] / 6
    print(
        "Exchange",
        "on " if enabled else "off",
        "| output",
        [round(x, 6) for x in law],
        "| hit",
        f"{hit:.6f}",
        "| optimum",
        f"{v.optimum:.6f}",
    )
