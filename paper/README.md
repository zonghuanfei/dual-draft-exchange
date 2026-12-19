# Conditional Path Allocation for Multi-Draft Speculative Decoding

[English PDF](PI-en.pdf) · [中文 PDF](PI-zh.pdf) · [Method](../docs/method.md) · [Experiment records](../docs/experiments.md)

The two preprints use the same equation, figure and table numbers. Section 4.3 is on page 4 in English and page 5 in Chinese. Appendix A.5 gives the equality criterion.

## Vector figures

| Figure | English | 中文 |
|---|---|---|
| 1. Conditional averaging | [SVG](figures/en/Fig1-conditional-averaging-en.svg) · [PDF](figures/en/Fig1-conditional-averaging-en.pdf) | [SVG](figures/zh/Fig1-conditional-averaging-zh.svg) · [PDF](figures/zh/Fig1-conditional-averaging-zh.pdf) |
| 2. Path allocation | [SVG](figures/en/Fig2-path-allocation-en.svg) · [PDF](figures/en/Fig2-path-allocation-en.pdf) | [SVG](figures/zh/Fig2-path-allocation-zh.svg) · [PDF](figures/zh/Fig2-path-allocation-zh.pdf) |
| 3. Depth profile | [SVG](figures/en/Fig3-depth-profile-en.svg) · [PDF](figures/en/Fig3-depth-profile-en.pdf) | [SVG](figures/zh/Fig3-depth-profile-zh.svg) · [PDF](figures/zh/Fig3-depth-profile-zh.pdf) |

## Evidence for each figure

1. [Three-token example](../examples/three_tokens.py) and [exact child objectives](../checks/strict_gain.py).
2. [Path inversion and interval decomposition](../checks/strict_gain.py).
3. Run `python reproduce.py` at the repository root. Use the D5N31 rows of `work/tables/depths.csv`. At each depth, subtract the UniVer probability from the PI probability and multiply by 100 for the percentage-point change. Summing the unrounded probability differences gives the gain in tokens per cycle.

The release contains the source code and numerical records needed for the reported results. Neither model weights nor benchmark prompt text are bundled.
