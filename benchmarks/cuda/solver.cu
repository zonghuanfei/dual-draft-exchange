// Single warp, top-32 draft weights q, target p on that support, 32 membership flags.
// out[0:32] = accepted branch masses; out[32:64] = unconditional on-support deficits.
// out[64] = total unconditional rejection mass; 65 = conditional remaining mass.
// out[66:98] = final on-support conditional probabilities; 98 = conditional outside.
#include "path.cuh"
template<int mode>
I void launch(const double* data,double* output,int k){
    const int i=idx();
    const double *in=data+96*blockIdx.x;
    double *out=output+99*blockIdx.x;
    int z=i;
    double q,p,v,L,R,ell,rho;
    {
        q=in[i];p=in[32+i];
        rank_sort(q,p,z);
        double b=q;
        #pragma unroll 1
        for(int j=1;j<k;j++)b=q*before(pref(b));
        b/=sum(b);
        double d,g;
        project(q,p,b,v,d,g);
        L=message<false>(q,d,g);R=message<true>(q,d,g);
        ell=d>0.?d/(d+g*L):0.;
        double rn=at(R,i+1);
        rho=d>0. && i<31?d/(d+g*rn):0.;
    }
    ui obs=__ballot_sync(MASK,in[64+i]>0.);
    ui S=__ballot_sync(MASK,(obs&(1u<<z))!=0);
    double win=addition<mode>(q,ell,rho,L,R,S);
    double mass=win*(v>p?p/v:1.),deficit=fmax(0.,p-v);
    double loss=sum(fmax(0.,v-p)),outside=fmax(0.,1.-sum(p)),den=sum(deficit)+outside;
    double left=fmax(0.,1.-sum(mass));
    double fac=den>0.?left/den:0.;
    out[z]=mass;out[32+z]=deficit;out[66+z]=mass+fac*deficit;
    if(!i){out[64]=loss;out[65]=left;out[98]=fac*outside;}
}
extern "C" __global__ void full0(const double* x,double* y,int k){launch<0>(x,y,k);}
extern "C" __global__ void full1(const double* x,double* y,int k){launch<1>(x,y,k);}
extern "C" __global__ void full2(const double* x,double* y,int k){launch<2>(x,y,k);}
