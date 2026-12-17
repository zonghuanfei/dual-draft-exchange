"""Build BF16 variants. Keep the reference reduction to reduce rounding differences."""

from pathlib import Path


def kernels(code):
    s = (code / "fuse.cu").read_text()
    a = s.index("__device__")
    b = s.index('extern "C" __global__ void gate')
    s = (
        s[:a]
        + """__device__ __forceinline__ float f(h16 a){ return __uint_as_float((unsigned)a<<16); }
__device__ __forceinline__ h16 h(float x){h16 y;asm("cvt.rn.bf16.f32 %0, %1;":"=h"(y):"f"(x));return y;}
extern "C" __global__ void scale(const h16*x,const float*mean,const h16*w,h16*y,int D,int n){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    float r=rsqrtf(__fadd_rn(mean[k/D],1e-6f));
    float z=f(h(f(x[k])*r));
    y[k]=h(z*f(w[k%D]));
}
"""
        + s[b:]
    )
    a = s.index('extern "C" __global__ void rot')
    pre = s[:a]
    for D in (64, 128):
        tail = s[a:].replace("void rot(", "void rot" + str(D) + "(")
        if D == 128:
            tail = (
                tail.replace("index>>6", "index>>7")
                .replace("index&63", "index&127")
                .replace("*64", "*128")
                .replace("index^32", "index^64")
                .replace("dim<32", "dim<64")
            )
        pre += tail + "\n"
    (code / "qfuse.cu").write_text(pre)
    return "qfuse.cu"
