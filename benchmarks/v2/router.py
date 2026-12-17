from pathlib import Path


def generate(code, modes):
    s = (code / "frozen_control.cu").read_text("utf8")
    assert len(modes) == 8
    modes.extend(["no_swap", "no_swap_tree", "tail", "gate", "prune", "last", "route", "ratio"])

    def rep(a, b):
        nonlocal s
        assert s.count(a) == 1, (a, s.count(a))
        s = s.replace(a, b)

    rep(
        'extern "C" __global__ void walk',
        (code / "certificate.cuh").read_text("utf8") + '\nextern "C" __global__ void walk',
    )
    rep(
        "int m=state[4];Real raw=probability(row);",
        "int m=state[4]; if(m>=12)m=4; Real raw=probability(row);",
    )
    rep("bool vertical=m==1", "int route=m; if(route>=12)m=4;\n    bool vertical=m==1")
    rep(
        "Real raw=probability(dr);",
        """int fast=0;
        if(route>=12 && reach[node]==0.){
            if(!i){
                reach[c]=reach[c+1]=0.; stop[node]=-1; output[node]=0;
                Real*lg=hist+(t*B+node)*80;
                lg[64]=a;lg[65]=b;lg[66]=lg[67]=lg[68]=0.;lg[72]=-1.;
            }
            __syncwarp();continue;
        }
        Real raw=probability(dr);""",
    )
    rep("int m=state[4];\n        if(m==11)", "int m=route>=12?4:route;\n        if(m==11)")
    rep(
        "Real Z=reduce(q*complement(q));",
        """Real pairPart=q*complement(q);
            Real Z=reduce(pairPart);
            if(route>=14 || (route==13 && c>=B))
                fast=certificate(q,x,Z,2.*pairPart/Z,a,b,pa,pb,res,route!=15);
            if(!fast){""",
    )
    rep("        Real R=reduce(res)+ox;", "        }\n        Real R=reduce(res)+ox;")
    rep("log[72]=raw;", "log[72]=fast;")
    (code / "route.cu").write_text(s, "utf8")
    return "route.cu"
