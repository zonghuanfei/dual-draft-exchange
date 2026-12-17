import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
"""Combined variant kernel for the expanded comparisons. All original arms kept.
10 redistributes the tiny safety mass in proportion to the non-head weights.
11 uses the fixed-head policy once the draft's own head probability reaches 1/2.
"""
from extension import additional


def adaptive_kernel(code, modes):
    additional(code)
    src = (code / "extension.cu").read_text()
    for a, b in [
        (
            "int m=state[4];Real q=proposal(probability(row),m);",
            """int m=state[4];Real raw=probability(row);
    if(m==11)m=lane(raw,0)>=.5?2:4;
    Real q=proposal(raw,m);""",
        ),
        ("m==3||m==4||m==6||m==7||m==8||m==9;", "m==3||m==4||m==6||m==7||m==8||m==9||m==10;"),
        ("if(m==3||m==4||m==8||m==9){", "if(m==3||m==4||m==8||m==9||m==10){"),
        (
            "bool vertical=m==1||m==2||m==4||m==6||m==9;",
            "bool vertical=m==1||m==2||m==4||m==6||m==9||m==10||m==11;",
        ),
        (
            "Real q=proposal(probability(dr),m),p=0.",
            """Real raw=probability(dr);
        int m=state[4];
        if(m==11)m=lane(raw,0)>=.5?2:4;
        Real q=proposal(raw,m),p=0.""",
        ),
        (
            "if(qmax>.999999)q=(1.-1.e-6)*q+1.e-6/32.;",
            """if(qmax>.999999){
        if(m==10){
            Real rem=reduce(idx()==0?0.:q);
            q=idx()==0?1.-1.e-6:q*(1.e-6/rem);
        }else q=(1.-1.e-6)*q+1.e-6/32.;
    }""",
        ),
        ("log[72]=tok;", "log[72]=raw;"),
    ]:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    (code / "adaptive.cu").write_text(src)
    assert len(modes) == 8
    modes.extend(["no_swap", "no_swap_tree", "tail", "gate"])
    return "adaptive.cu"
