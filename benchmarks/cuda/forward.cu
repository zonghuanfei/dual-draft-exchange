// Qwen2.5 BF16 decode, 64-d or 128-d heads. Same rounding points as the reference.
// No hardware settings, no driver changes. CUDA pointers are current-stream tensors.
typedef unsigned short BF;
typedef long long ll;
#define I __device__ __forceinline__
I float cv(BF x){return __uint_as_float(((unsigned)x)<<16);}
I BF bf(float x){
    unsigned u=__float_as_uint(x);
    if((u&0x7fffffffU)>0x7f800000U)return (BF)0x7fc0u;
    return (BF)((u+0x7fffU+((u>>16)&1U))>>16);
}
I float roundb(float x){return cv(bf(x));}
extern "C" __global__ void squares(const BF* x,float* table,int N) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N){float a=cv(x[i]);table[i]=a*a;}
}
extern "C" __global__ void normscale(const BF* x,const BF* w,const float* ms,BF* out,int width,int N){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N)out[i]=bf(roundb(cv(x[i])*rsqrtf(ms[i/width]+1.e-6f))*cv(w[i%width]));
}
// Each warp owns 32 rotary pairs. The physical KV positions are
// read from write[]; position IDs need not be equal to physical positions.
extern "C" __global__ void rotary_cache(const BF*y,const BF*C,const BF*S,const ll*rot,const ll*write,
                                      BF*qa,BF*kv,int H,int K,int L,int cap,int heads,int D){
    int id=blockIdx.x*blockDim.x+threadIdx.x,half=D/2,g=id/half,j=id%half;
    if(g>=heads)return;
    int W=H+2*K;int t=g/W,hd=g%W;
    int s=g*D+j;BF x=y[s],z=y[s+half];
    if(hd<H+K){
        int r=(int)rot[t]*D+j;
        float co=cv(C[r]),si=cv(S[r]),a=cv(x),b=cv(z);
        x=bf(roundb(a*co)-roundb(b*si));z=bf(roundb(b*co)+roundb(a*si));
    }
    if(hd<H){
        int d=((t/L*H+hd)*L+t%L)*D+j;
        qa[d]=x;qa[d+half]=z;
    }else{
        int d=((hd-H)*cap+(int)write[t])*D+j;
        kv[d]=x;kv[d+half]=z;
    }
}
// Cache reference torch BF16 SiLU on the 65536 bfloat16 bit patterns.
extern "C" __global__ void gate(const BF*x,const BF*silu,BF*out,int D,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        int j=(i/D)*D+i;
        out[i]=bf(cv(silu[x[j]])*cv(x[j+D]));
    }
}
