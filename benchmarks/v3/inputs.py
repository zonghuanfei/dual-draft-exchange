"""Top-32 weights only. Rows within each block preserve the original prompt order."""

from pathlib import Path
import json, numpy as np

archive = Path(__file__).resolve().parents[2] / "results" / "v3"
tags = ["smol", "small_big", "small_four", "big_four"]


def compare(which):
    i = tags.index(which)
    with np.load(archive / "probabilities.npz", allow_pickle=False) as r:
        return tuple(
            np.ascontiguousarray(r[key][480 * i : 480 * (i + 1)]) for key in ("q", "p")
        )
