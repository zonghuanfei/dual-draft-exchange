"""Only the supplementary sweep uses this extension. Keep the main kernel unchanged."""

from pathlib import Path


def additional(code):
    s = (code / "paths.cu").read_text()
    changes = [
        ("m==3||m==4||m==6||m==7;", "m==3||m==4||m==6||m==7||m==8||m==9;"),
        ("if(m==3||m==4){", "if(m==3||m==4||m==8||m==9){"),
        ("m==1||m==2||m==4||m==6;", "m==1||m==2||m==4||m==6||m==9;"),
        (
            "S s=construct<5>(q,x*Z,2);",
            "S s=(m==8||m==9)?construct<6>(q,x*Z,2):construct<5>(q,x*Z,2);",
        ),
        (
            "Real R=reduce(res)+ox;",
            """// If the post-correction draw lands on the other candidate, credit it.
        // This gives the ablated policy the full benefit of accidental matches.
        if(m==8||m==9){
            Real mass=reduce(res)+ox+(1.-u);
            Real f=mass>0.?pos(1.-pa-pb)/mass:0.;
            pa+=f*lane(res,a);pb+=f*lane(res,b);
            if(i==a||i==b)res=0.;
        }
        Real R=reduce(res)+ox;""",
        ),
    ]
    for a, b in changes:
        assert a in s
        s = s.replace(a, b)
    (code / "extension.cu").write_text(s)
