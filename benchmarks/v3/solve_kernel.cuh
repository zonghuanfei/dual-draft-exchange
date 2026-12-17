// Identical input, normalization, full residual vector, lower/upper branch probabilities.
template<int mode>
I void testnode(const Real *in,Real *out){
    int i=idx(),t=blockIdx.x;
    in+=t*66;out+=t*35;
    Real q=in[i],p=in[i+32];int a=int(in[64]),b=int(in[65]);
    Real Z=reduce(q*complement(q));
    S s=construct<mode>(q,p*Z,2);
    int ca=__ffs(__ballot_sync(ALL,s.id==a))-1,cb=__ffs(__ballot_sync(ALL,s.id==b))-1;
    Real ar=mark(s,ca),br=mark(s,cb);
    Real win=cap(reduce(ar*psum(br)));
    Real keep=s.rem>0.?s.p/(s.rem+s.p):1.;
    Real pa=win*lane(keep,ca),pb=(1.-win)*lane(keep,cb);
    Real hit=1.-reduce(pos(s.rem))/Z;
    out[3+s.id]=pos(-s.rem)/Z;
    if(!i){out[0]=hit;out[1]=pa;out[2]=pb;}
}
extern "C" __global__ void scan5(const Real*in,Real*out){testnode<5>(in,out);}
extern "C" __global__ void iso7(const Real*in,Real*out){testnode<7>(in,out);}
extern "C" __global__ void hull8(const Real*in,Real*out){testnode<8>(in,out);}
extern "C" __global__ void min9(const Real*in,Real*out){testnode<9>(in,out);}