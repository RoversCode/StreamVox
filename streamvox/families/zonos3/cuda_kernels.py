# Adapted from Zyphra ZONOS3-Mini models/lm.py, MIT.
# Copyright (c) 2026 Zyphra, Inc. See third_party/licenses/zonos3-mini-MIT.txt.
"""ZONOS3-Mini 的全层残差注意力、递归记忆及 GGUF Q4_0 稀疏专家。"""

BACKBONE = r"""
// Bank is [source, token, 1024]. Each source is normalized once for use as a key.
// Only evaluate scores for the active query. The values stay unnormalized.
KERNEL void mix(float *bank,float *inverse,const float *query,const float *weight,
                const float *steering,float *out,int idx,float eps){
    __shared__ float scores[32];
    int r=blockIdx.x,n=gridDim.x,base=idx*n+r;
    float *src=bank+base*1024;
    float ss=0.f;
    for(int i=T;i<1024;i+=N){
        float y=src[i]+(steering?steering[i]:0.f);
        src[i]=y;
        ss+=y*y;
    }
    float scale=rsqrtf(block_sum(ss)/1024.f+eps);
    if(T==0)inverse[base]=scale;
    __syncthreads();
    for(int j=T/32;j<=idx;j+=N/32){
        const float *a=bank+(j*n+r)*1024;
        float dot=0.f;
        for(int i=T%32;i<1024;i+=32)dot+=a[i]*query[idx*1024+i];
        dot=warp_sum(dot);
        if(!(T&31))scores[j]=dot*inverse[j*n+r];
    }
    __syncthreads();
    if(T<32){
        float val=T<=idx?scores[T]:-1.e32f;
        val=expf(val-__shfl_sync(0xffffffff,warp_max(val),0));
        scores[T]=val/__shfl_sync(0xffffffff,warp_sum(val),0);
    }
    __syncthreads();
    float v[4]={};
    for(int j=0;j<=idx;j++){
        const float *a=bank+(j*n+r)*1024;
        #pragma unroll
        for(int k=0;k<4;k++)v[k]+=scores[j]*a[T+k*256];
    }
    ss=0.f;
    for(int k=0;k<4;k++)ss+=v[k]*v[k];
    scale=rsqrtf(block_sum(ss)/1024.f+eps);
    for(int k=0;k<4;k++)out[r*1024+T+k*256]=v[k]*scale*weight[T+k*256];
}

// Three left-context taps persist between steps. Position zero always starts from silence.
KERNEL void convolve_gdn(const float *x,const float *taps,const float *dt,const float *a,
                         float *past,float *qkv,float *factor,const int *position,int n){
    int h=blockIdx.x,j=h*128+T;
    float t0=taps[j*4],t1=taps[j*4+1],t2=taps[j*4+2],t3=taps[j*4+3];
    float x0=*position?past[j]:0.f;
    float x1=*position?past[j+1536]:0.f;
    float x2=*position?past[j+3072]:0.f;
    for(int r=0;r<n;r++){
        float x3=x[r*2056+j];
        float z=silu(t0*x0+t1*x1+t2*x2+t3*x3);
        x0=x1;x1=x2;x2=x3;
        if(h<8){
            z*=rsqrtf(block_sum(z*z)+1.e-6f);
            if(h<4)z*=.08838834764831845f;
        }else if(T==0){
            int i=h-8;
            float alpha=x[2056*r+2048+i]+dt[i];
            float step=fmaxf(alpha,0.f)+log1pf(expf(-fabsf(alpha)));
            factor[8*r+i]=expf(-expf(a[i])*step);
            factor[8*r+4+i]=1.f/(1.f+expf(-x[2056*r+2052+i]));
        }
        qkv[r*1536+j]=z;
    }
    past[j]=x0;past[j+1536]=x1;past[j+3072]=x2;
}
// A warp owns a single value channel of the [4,128,128] recurrent state. During
// prefill, keep this row in registers and step through the causal sequence in order.
KERNEL void delta_rule(const float *qkv,const float *factor,float *state,float *out,
                       const int *position,int n) {
    int i=(blockIdx.x*N+T)/32,h=i/128,j=T%32;
    float m[4];
    for(int k=0;k<4;k++)m[k]=*position?state[i*128+j+k*32]:0.f;
    for(int r=0;r<n;r++){
        const float *q=qkv+r*1536+h*128+j;
        float decay=factor[r*8+h],beta=factor[r*8+4+h];
        float prediction=0.f;
        for(int k=0;k<4;k++){
            m[k]*=decay;
            prediction+=m[k]*q[512+k*32];
        }
        prediction=__shfl_sync(0xffffffff,warp_sum(prediction),0);
        float correction=(qkv[r*1536+1024+i]-prediction)*beta;
        float y=0.f;
        for(int k=0;k<4;k++){
            m[k]+=correction*q[512+k*32];
            y+=m[k]*q[k*32];
        }
        y=warp_sum(y);
        if(!j)out[r*512+i]=y;
    }
    for(int k=0;k<4;k++)state[i*128+j+k*32]=m[k];
}
KERNEL void gate_gdn(const float *x,float *y,const float *w) {
    int h=blockIdx.x,r=h/4,j=h*128+T;
    float a=y[j],b=silu(x[r*2056+1536+(h%4)*128+T]);
    y[j]=a*rsqrtf(block_sum(a*a)/128.f+1.e-5f)*w[T]*b;
}

// Routing uses corrected logits only for selecting experts. Their mixing weights
// use the original logits. Break a tie by taking the lowest remaining index.
KERNEL void route(const float *scores,const float *bias,int *ids,float *prob){
    int r=blockIdx.x;
    scores+=64*r;
    float a=scores[T]-bias[T],b=scores[T+32]-bias[T+32];
    float u=fmaxf(a,b);
    float peak=__shfl_sync(0xffffffff,warp_max(u),0);
    unsigned first=__ballot_sync(0xffffffff,a==peak),second=__ballot_sync(0xffffffff,b==peak);
    int i=first?__ffs(first)-1:__ffs(second)+31;
    a=T==i?-1.e32f:a;b=T+32==i?-1.e32f:b;
    u=fmaxf(a,b);
    peak=__shfl_sync(0xffffffff,warp_max(u),0);
    first=__ballot_sync(0xffffffff,a==peak);second=__ballot_sync(0xffffffff,b==peak);
    int j=first?__ffs(first)-1:__ffs(second)+31;
    if(!T){
        float p=1.f/(1.f+expf(scores[j]-scores[i]));
        ids[r*2]=i;ids[r*2+1]=j;
        prob[r*2]=p;prob[r*2+1]=1.f-p;
    }
}
// Each byte contains weights at columns j and j+16, sharing one FP16 scale per 32.
// Retain the exact checkpoint quantization. The unselected experts are never read.
template<int D> INLINE float q4_dot(const unsigned char *data,const float *scales,
                                    int row,const float *x){
    int lane=T%32;
    float sum=0.f;
    #pragma unroll
    for(int i=lane;i<D/2;i+=32){
        int j=i/16*32+(i%16);
        unsigned char p=data[row*(D/2)+i];
        float s=scales[row*(D/32)+i/16];
        sum+=s*((int(p&15)-8)*x[j]+(int(p>>4)-8)*x[j+16]);
    }
    return warp_sum(sum);
}
KERNEL void expert_gate(const unsigned char *gate,const float *gs,const unsigned char *up,
                        const float *us,const int *ids,const float *x,float *out){
    int i=(blockIdx.x*N+T)/32,r=i/1536;
    int row=ids[r]*1536+i%1536;
    x+=r/2*256;
    float g=q4_dot<256>(gate,gs,row,x);
    float u=q4_dot<256>(up,us,row,x);
    if(!(T%32))out[i]=silu(g)*u;
}
KERNEL void expert_down(const unsigned char *down,const float *scales,const int *ids,
                        const float *prob,const float *x,float *out){
    int i=(blockIdx.x*N+T)/32,r=i/256*2;
    float a=q4_dot<1536>(down,scales,ids[r]*256+i%256,x+r*1536);
    float b=q4_dot<1536>(down,scales,ids[r+1]*256+i%256,x+(r+1)*1536);
    if(!(T%32))out[i]=a*prob[r]+b*prob[r+1];
}
"""
NAMES = ("mix", "convolve_gdn", "delta_rule", "gate_gdn", "route", "expert_gate", "expert_down")
