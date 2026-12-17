// q is the product weight before conditioning on distinctness. x=u*p on draft support.
// The switch is computed over the *entire* distribution before using a,b.
// status 0 = rank-exchange fallback; 1 = direct inclusion; 2 = saturated set.
I Real maximum32(Real x){
    #pragma unroll
    for (int j=16;j;j>>=1)x=fmax(x,__shfl_xor_sync(ALL,x,j));
    return x;
}
I int certificate(Real q,Real x,Real Z,Real incl,int a,int b,Real &pa,Real &pb,Real &res,bool allowHigh){
    bool H=allowHigh && x>=incl && incl>0.;
    ui bits=__ballot_sync(ALL,H);
    Real denom=incl,highMass=0.;
    if(bits){
        // Avoid cancellation in the complement of the largest remaining atom.
        Real l=H?0.:q;
        int im=__ffs(__ballot_sync(ALL,!H))-1;
        Real rest=reduce(idx()==im?0.:l);
        Real allL=reduce(l);
        denom=2.*q*(idx()==im?rest:pos(allL-l))/Z;
        highMass=reduce(H?q:0.);
    }
    Real r=(H||x==0.)?0.:(denom>0.?x/denom:1.e50);
    Real top=maximum32(r);
    int which=__ffs(__ballot_sync(ALL,r==top))-1;
    Real second=maximum32(idx()==which?0.:r);
    if(top+second>1.-1e-12)return 0;
    bool ha=(bits>>a)&1u,hb=(bits>>b)&1u;
    Real ra=lane(r,a),rb=lane(r,b);
    pa=(ha||hb)?(ha?(hb?.5:1.):0.):ra;
    pb=(ha||hb)?(hb?(ha?.5:1.):0.):rb;
    // For H-H pairs the split is one half. Recover exactly the unassigned high-token demand.
    res=H?pos((x-incl)+q*pos(highMass-q)/Z):0.;
    return bits?2:1;
}