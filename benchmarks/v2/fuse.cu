// Standalone FP16 inference primitives for profiling. No external includes.
typedef unsigned short h16;
__device__ __forceinline__ float f(h16 x){float z;asm("cvt.f32.f16 %0, %1;":"=f"(z):"h"(x));return z;}
__device__ __forceinline__ h16 h(float x){h16 y;asm("cvt.rn.f16.f32 %0, %1;":"=h"(y):"f"(x));return y;}
__device__ __forceinline__ float sum_warp(float z){
#pragma unroll
    for(int j=16;j>0;j/=2)z+=__shfl_xor_sync(0xffffffff,z,j);
    return z;
}
extern "C" __global__ void rms(const h16*x,const h16*w,h16*y,int width){
    int i=threadIdx.x,off=blockIdx.x*width;
    __shared__ float norm[32];
    float v=0.f;
    for(int j=i;j<width;j+=blockDim.x){float a=f(x[off+j]);v+=a*a;}
    v=sum_warp(v);
    if((i&31)==0)norm[i>>5]=v;
    __syncthreads();
    if(i<32){
        float s=sum_warp(i<(blockDim.x>>5)?norm[i]:0.f);
        if(i==0)norm[0]=rsqrtf(s/(float)width+1.e-5f);
    }
    __syncthreads();
    float r=norm[0];
    for(int j=i;j<width;j+=blockDim.x)y[off+j]=h(f(h(f(x[off+j])*r))*f(w[j]));
}
extern "C" __global__ void gate(const h16*x,h16*y,int width,int n){
    int i=threadIdx.x+blockDim.x*blockIdx.x;
    if(i>=n)return;
    int off=i+(i/width)*width;
    float a=f(x[off]);
    y[i]=h(f(h(a/(1.f+expf(-a))))*f(x[off+width]));
}
extern "C" __global__ void rot(const h16*x,const h16*c,const h16*s,const long long*write,h16*Q,h16*KV,int H,int K,int L,int C,int n){
    int index=threadIdx.x+blockDim.x*blockIdx.x;
    int all=H+2*K,z=index>>6,dim=index&63,token=z/all;
    if(token>=n)return;
    int head=z-token*all;
    if(head>=H+K){
        KV[((K+head-H-K)*C+write[token])*64+dim]=x[index];return;
    }
    float a=f(x[index]),b=f(x[index^32]);
    float p=f(h(a*f(c[token*64+dim])));
    float t=f(h((dim<32?-b:b)*f(s[token*64+dim])));
    h16 r=h(p+t);
    if(head<H)Q[((token/L*H+head)*L+token%L)*64+dim]=r;
    else KV[((head-H)*C+write[token])*64+dim]=r;
}