"""CUDA 流式注意力。位置和 KV 保留在显存中，每次重放从输入位置读取有效范围。"""

from __future__ import annotations

from .voice_cuda import Buffer, Lane

_SOURCE = r"""
#define KERNEL extern "C" __global__
#define INLINE __device__ __forceinline__
#define T threadIdx.x
#define N blockDim.x
INLINE float warp_sum(float x) {
    for(int i=16;i;i>>=1) x+=__shfl_down_sync(0xffffffff,x,i);
    return x;
}
INLINE float block_sum(float x) {
    __shared__ float s[32];
    x=warp_sum(x);
    if((T&31)==0) s[T/32]=x;
    __syncthreads();
    float y=(T%32 < N/32) ? s[T%32] : 0.f;
    y=warp_sum(y);
    __syncthreads();
    return __shfl_sync(0xffffffff,y,0);
}
INLINE float warp_max(float x) {
    for(int i=16;i;i>>=1) x=fmaxf(x,__shfl_down_sync(0xffffffff,x,i));
    return x;
}
INLINE float block_max(float x) {
    __shared__ float s[32];
    x=warp_max(x);
    if((T&31)==0) s[T/32]=x;
    __syncthreads();
    float y=(T%32 < N/32) ? s[T%32] : -1.e32f;
    return __shfl_sync(0xffffffff,warp_max(y),0);
}
INLINE float silu(float x){return x/(1.f+expf(-x));}
INLINE float gelu(float x){return .5f*x*(1.f+erff(.7071067811865475f*x));}

KERNEL void svx_norm(const float *x, float *y, const float *w, const float *bias, int d, float eps) {
    x+=blockIdx.x*d; y+=blockIdx.x*d;
    float mean=0.f;
    if(bias) {
        for(int j=T;j<d;j+=N) mean+=x[j];
        mean=block_sum(mean)/d;
    }
    float ss=0.f;
    for(int j=T;j<d;j+=N){float z=x[j]-mean; ss+=z*z;}
    float inv=rsqrtf(block_sum(ss)/d+eps);
    for(int j=T;j<d;j+=N) y[j]=(x[j]-mean)*inv*(w?w[j]:1.f)+(bias?bias[j]:0.f);
}
KERNEL void add(const float *src, float *dst, const float *weight, const float *bias, int d, int count) {
    int i=blockIdx.x*N+T;
    if(i<count) dst[i]+=((src?src[i]:0.f)+(bias?bias[i%d]:0.f))*(weight?weight[i%d]:1.f);
}
KERNEL void swiglu(const float *gu, float *y, int d, int count) {
    int i=blockIdx.x*N+T;
    if(i<count){
        int j=i+(i/d)*d;
        y[i]=silu(gu[j])*gu[j+d];
    }
}
// The input is [rows, Q + K + V].  Qwen uses split-half RoPE. ZAC and ZONOS use adjacent pairs.
// Each warp rotates one head and the cache is circular only for local attention.
KERNEL void rope_kv(const float *x, const float *bias, float *q, float *kv,
                    const int *start, int heads, int groups, int width,
                    int cap, int stride, int split, const float *temp, float eps) {
    int r=blockIdx.x, h=blockIdx.y, dim=heads*width, size=groups*width;
    int pos=(*start)*stride+r;
    int p=(pos%cap)*2*size;
    int column=h*width, row=r*(dim+2*size);
    float *out=h<heads ? q+r*dim+column : kv+p+column-dim;
    float scale=1.f;
    if(temp){
        float ss=0.f;
        for(int i=T;i<width;i+=32){float z=x[row+column+i];ss+=z*z;}
        scale=rsqrtf(__shfl_sync(0xffffffff,warp_sum(ss),0)/width+eps);
        if(h<heads)scale*=temp[h];
    }
    if(h>=heads){
        for(int i=T;i<width;i+=32)out[size+i]=x[row+column+size+i]+(bias?bias[column+size+i]:0.f);
    }
    for(int j=T;j<width/2;j+=32){
        int a=split?j:2*j, b=split?j+width/2:a+1;
        float u=(x[row+column+a]+(bias?bias[column+a]:0.f))*scale;
        float v=(x[row+column+b]+(bias?bias[column+b]:0.f))*scale;
        float s,c;
        sincosf(pos*expf(-(split?13.815510558f:9.210340372f)*(2*j)/width),&s,&c);
        out[a]=u*c-v*s;out[b]=u*s+v*c;
    }
}
// Blocks have four warps. Split long global attention into tiles with online softmax.
KERNEL void attend(const float *q, const float *kv, float *y, const int *start,
                   int heads,int groups,int d,int window,int cap,int stride,const float *gate){
    __shared__ float logits[512];
    int r=blockIdx.x,h=blockIdx.y, pos=(*start)*stride+r;
    int size=groups*d, key=(h/(heads/groups))*d;
    int first=window?max(0,pos+1-window):0;
    q+=(r*heads+h)*d;
    float peak=-1.e32f, denom=0.f,total=0.f;
    for(int base=first;base<=pos;base+=512) {
        int count=min(512,pos-base+1);
        for(int j=T/32;j<count;j+=N/32) {
            const float *k=kv+((base+j)%cap)*2*size+key;
            float score=0.f;
            for(int i=T%32;i<d;i+=32) score+=q[i]*k[i];
            score=warp_sum(score);
            if((T&31)==0)logits[j]=score*rsqrtf(float(d));
        }
        __syncthreads();
        float high=peak;
        for(int j=T;j<count;j+=N)high=fmaxf(high,logits[j]);
        high=block_max(high);
        float factor=expf(peak-high);
        float sum=0.f;
        for(int j=T;j<count;j+=N){float a=expf(logits[j]-high);logits[j]=a;sum+=a;}
        denom=denom*factor+block_sum(sum);peak=high;
        total*=factor;
        if(T<d){
            for(int j=0;j<count;j++)total+=logits[j]*kv[((base+j)%cap)*2*size+size+key+T];
        }
        __syncthreads();
    }
    if(T<d)y[(r*heads+h)*d+T]=total/denom*(gate?1.f/(1.f+expf(-gate[r*heads+h])):1.f);
}
"""


_BF16 = r"""
INLINE float decode_bf16(unsigned short v){return __uint_as_float(((unsigned)v)<<16);}
KERNEL void expand_bf16(const unsigned short *w,float *out,int count) {
    int i=blockIdx.x*N+T;
    if(i<count)out[i]=decode_bf16(w[i]);
}
// Small-row projection. Read original BF16 bits once, share weights across the
// guidance batch, and accumulate the dot products with full FP32 activations.
template<int B,int W,int V>
INLINE void bf16_rows(const unsigned short *w,const float *x,float *y,int rows,int d){
    int r=(blockIdx.x*128+T)/(32*W);
    float sum[B]={};
    for(int i=(T%(32*W))*V;i<d;i+=32*W*V){
        float values[V];
        #pragma unroll
        for(int j=0;j<V;j++)values[j]=decode_bf16(w[r*d+i+j]);
        #pragma unroll
        for(int p=0;p<B;p++){
            #pragma unroll
            for(int j=0;j<V;j++)sum[p]+=x[p*d+i+j]*values[j];
        }
    }
    __shared__ float partial[4*B];
    #pragma unroll
    for(int p=0;p<B;p++){
        float z=warp_sum(sum[p]);
        if(T%32==0) {
            if(W==1)y[p*rows+r]=z;
            else partial[p*4+T/32]=z;
        }
    }
    if(W>1){
        __syncthreads();
        if(T%(32*W)==0){
            for(int p=0;p<B;p++){
                float z=0.f;
                for(int j=0;j<W;j++)z+=partial[p*4+T/32+j];
                y[p*rows+r]=z;
            }
        }
    }
}
#define BF16_KERNEL(b,w,v) \
KERNEL void vector_##b##_##w(const unsigned short *a,const float *x,float *y,int rows,int d){ \
    bf16_rows<b,w,v>(a,x,y,rows,d); \
}
BF16_KERNEL(1,1,1)
BF16_KERNEL(1,2,2)
BF16_KERNEL(1,4,2)
BF16_KERNEL(2,1,1)
BF16_KERNEL(2,2,2)
BF16_KERNEL(2,4,2)
BF16_KERNEL(6,1,1)
BF16_KERNEL(6,2,2)
BF16_KERNEL(6,4,2)
"""


def install_bf16(lane):
    names = [f"vector_{b}_{w}" for b in (1, 2, 6) for w in (1, 2, 4)]
    lane.load(_SOURCE + _BF16, ("expand_bf16", *names))


def install(lane: Lane, extra="", names=()):
    lane.load(_SOURCE + extra, ("svx_norm", "add", "swiglu", "rope_kv", "attend", *names))


def norm(lane: Lane, x: Buffer, target: Buffer, weight=None, bias=None, eps=1.0e-6):
    rows, d = x.shape
    if x.shape != target.shape or any(w and w.size != d for w in (weight, bias)):
        raise ValueError("CUDA norm 维度不匹配")
    lane.kernel("svx_norm", rows, 128, x, target, weight, bias, d, float(eps))


def add(lane, src, dst, weight=None, bias=None):
    if src.shape != dst.shape or any(w and w.size != src.shape[1] for w in (weight, bias)):
        raise ValueError("CUDA 残差维度不匹配")
    lane.kernel("add", (src.size + 255) // 256, 256, src, dst, weight, bias, src.shape[1], src.size)


def attention(
    lane,
    x,
    q,
    cache,
    out,
    start,
    heads,
    groups,
    window,
    *,
    bias=None,
    split=False,
    stride=1,
    temp=None,
    eps=1.0e-6,
    gate=None,
):
    rows, dim = q.shape
    width = dim // heads
    cap = cache.shape[0]
    if (
        heads % groups
        or dim % heads
        or width not in (32, 64, 128)
        or cache.shape != (cap, 2 * groups * width)
        or x.shape != (rows, dim + 2 * groups * width)
        or out.shape != q.shape
        or (bias and bias.size != x.shape[1])
        or (temp and temp.size != heads)
        or (gate and gate.shape != (rows, heads))
        or (window and window + rows - 1 > cap)
    ):
        raise ValueError("CUDA 注意力维度不匹配")
    lane.kernel(
        "rope_kv",
        (rows, heads + groups),
        32,
        x,
        bias,
        q,
        cache,
        start,
        heads,
        groups,
        width,
        cap,
        stride,
        int(split),
        temp,
        float(eps),
    )
    lane.kernel(
        "attend",
        (rows, heads),
        128,
        q,
        cache,
        out,
        start,
        heads,
        groups,
        width,
        window or 0,
        cap,
        stride,
        gate,
    )
