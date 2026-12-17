import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import *


def graph(fn, rpt):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(rpt):
            fn()
    return g
