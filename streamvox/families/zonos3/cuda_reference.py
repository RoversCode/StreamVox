"""ZONOS3 参考编码的 CUDA 路径。逐层上传，不在常驻推理流里保留编码器或工作区。"""

from __future__ import annotations

import numpy as np

from ...backends import voice_kernels as ops
from ...backends.voice_cuda import Lane
from .reference import ReferenceEncoder

_KERNELS = r"""
INLINE float bf(float x){
    unsigned v=__float_as_uint(x);
    return __uint_as_float((v+0x7fffu+((v>>16)&1u))&0xffff0000u);
}
// mode 1: conv (round before bias); 2: SiLU; 3: GELU.
KERNEL void ref_cast(float *x,const float *bias,int d,int count,int mode){
    int i=blockIdx.x*N+T;
    if(i>=count)return;
    float z=x[i];
    if(mode==1)z=bf(z);
    if(bias)z+=bias[i%d];
    if(mode==2)z=silu(z);
    if(mode==3)z=gelu(z);
    x[i]=bf(z);
}
KERNEL void ref_skip(float *x,const float *h,float scale,int count,int round){
    int i=blockIdx.x*N+T;
    if(i<count){float y=x[i]+bf(scale*h[i]);x[i]=round?bf(y):y;}
}
KERNEL void ref_gather(const float *x,float *y,int c,int taps,int stride,int dilation,int offset,int count){
    int i=blockIdx.x*N+T;
    if(i>=count)return;
    int col=i/c;
    int step=(col/taps+offset+1)*stride-1-(taps-1-col%taps)*dilation;
    y[i]=(step>=0)?x[step*c+(i%c)]:0.f;
}
KERNEL void ref_snake(const float *x,const float *alpha,const float *inv,float *y,int d,int count){
    int i=blockIdx.x*N+T;
    if(i<count){
        float s=sinf(x[i]*alpha[i%d]);
        y[i]=bf(x[i]+inv[i%d]*s*s);
    }
}
KERNEL void ref_patch(const float *x,float *y,int c,int patch,int count){
    int i=blockIdx.x*N+T;
    if(i<count)y[i]=x[((i/(patch*c))*patch+i%patch)*c+(i/patch)%c];
}
KERNEL void ref_glu(const float *in,float *out,int d,int count){
    int i=blockIdx.x*N+T;
    if(i>=count)return;
    int k=i+(i/d)*d;
    out[i]=bf(in[k]/(1.f+expf(-in[k+d])));
}
KERNEL void ref_depth(const float *x,const float *w,float *y,int taps,int d,int count){
    int i=blockIdx.x*N+T;
    if(i>=count)return;
    int p=i/d;
    float a=0.f;
    for(int j=max(0,taps-1-p);j<taps;j++) a+=x[i-(taps-1-j)*d]*w[(i%d)*taps+j];
    y[i]=bf(a);
}
KERNEL void ref_rotate(float *qkv,int d,int count){
    int i=(blockIdx.x*N+T)*2;
    if(i>=count||i%(3*d)>=2*d)return;
    int pos=i/(3*d);
    float phi=pos*powf(10000.f,-(i%64)*(1.f/64));
    float c=cosf(phi),s=sinf(phi);
    float a=qkv[i],b=qkv[i+1];
    qkv[i]=bf(c*a-s*b);qkv[i+1]=bf(s*a+c*b);
}
// Complete SSL attention with clipped relative distances, or causal local MOSS attention.
// Each block computes one 64-channel head. The max valid key span is 999 (SSL).
KERNEL void ref_attn(const float *q,const float *k,const float *v,float *out,
                     const float *dist,int stride,int window){
    __shared__ float scores[1024];
    int pos=blockIdx.x,h=blockIdx.y;
    int first=window?max(0,pos+1-window):0;
    int n=window?pos+1-first:int(gridDim.x);
    q+=pos*stride+h*64; k+=first*stride+h*64;v+=first*stride+h*64;
    int col=(T&31);
    float q0=q[col],q1=q[32+col],peak=-1.e32f;
    for(int j=T/32;j<n;j+=N/32){
        const float *key=k+j*stride;
        float s=warp_sum(q0*key[col]+q1*key[col+32]);
        if(dist){
            const float *bias=dist+min(72,max(0,j-pos+64))*64;
            float r=warp_sum(q0*bias[col]+q1*bias[col+32]);
            s=bf(bf(s)*.125f+bf(r)*.125f);
        }else{s*=.125f;}
        if(!col){
            scores[j]=s;
            peak=fmaxf(peak,s);
        }
    }
    peak=block_max(peak);
    float sum=0.f;
    for(int j=T;j<n;j+=N){
        float a=expf(scores[j]-peak);
        sum+=a;scores[j]=a;
    }
    float inv=1.f/block_sum(sum);
    if(dist){
        for(int j=T;j<n;j+=N)scores[j]=bf(scores[j]*inv);
        inv=1.f;
    }
    __syncthreads();
    if(T<64){
        float y=0.f;
        for(int j=0;j<n;j++)y+=scores[j]*v[j*stride+T];
        out[(pos*gridDim.y+h)*64+T]=bf(y*inv);
    }
}
"""

_NAMES = (
    "ref_cast",
    "ref_skip",
    "ref_gather",
    "ref_snake",
    "ref_patch",
    "ref_glu",
    "ref_depth",
    "ref_rotate",
    "ref_attn",
)


class ReferenceOps:
    def __init__(self, lane):
        self.lane = lane
        ops.install(lane, _KERNELS, _NAMES)

    def apply(self, op, count, *args):
        self.lane.kernel(op, (count + 255) // 256, 256, *args, count)

    def cast(self, x, bias=None, mode=0):
        if bias is not None and bias.size != x.shape[-1]:
            raise ValueError("参考编码器偏置维度不匹配")
        self.lane.kernel("ref_cast", (x.size + 255) // 256, 256, x, bias, x.shape[-1], x.size, mode)
        return x

    def upload(self, slot, data, *, rounded=False):
        buf = self.lane.tensor(slot, data.shape)
        self.lane.write(buf, data)
        return self.cast(buf) if rounded else buf

    def conv(self, x, weight, bias, out, stride=1, dilation=1):
        k, channels, dim = weight.shape
        if x.shape[1] != dim or out.shape != (x.shape[0] // stride, channels):
            raise ValueError("参考卷积形状不符")
        matrix = weight.transpose(1, 0, 2).reshape(channels, -1)
        w = self.upload("matrix", matrix, rounded=True)
        if k == stride == 1:
            self.lane.linear(x, w, out)
        else:
            for first in range(0, out.shape[0], 8192):
                n = min(8192, out.shape[0] - first)
                part = self.lane.tensor("windows", (n, dim * k))
                self.apply("ref_gather", part.size, x, part, dim, k, stride, dilation, first)
                self.lane.linear(part, w, out.view((n, channels), first * channels))
        self.cast(out, self.upload("bias", bias.reshape(-1), rounded=True), 1)

    def attention(self, q, k, v, out, *, window=0, dist=None):
        n, dim = out.shape
        width = dim if dist is not None else 3 * dim
        if (
            dim % 64
            or (dist is not None and (n > 1024 or dist.shape != (73, 64)))
            or (dist is None and not 1 <= window <= 1024)
        ):
            raise ValueError("参考编码器注意力窗口不匹配")
        self.lane.kernel("ref_attn", (n, dim // 64), 128, q, k, v, out, dist, width, window)


class CudaReference(ReferenceEncoder):
    """声学卷积、80 层 MOSS 和 16 层 Wav2Vec2-BERT 在独立的短期 CUDA 流上运行。"""

    def __init__(self, root, index):
        super().__init__(root)
        # 每次上传完成后才读下一层，两个编码器共用一份主机缓冲。
        self._matrix = np.empty(1280 * 5120 * 4, np.uint8)
        self.lane = Lane(index)
        try:
            self.gpu = ReferenceOps(self.lane)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.lane.close()

    def _norm(self, store, name, x, target, activation=0):
        w = self.gpu.upload("norm", store.array(name + ".weight"))
        bias = self.gpu.upload("bias", store.array(name + ".bias"))
        eps = store.meta("eps" if store is self.teacher else "ln_eps")
        ops.norm(self.lane, x, target, w, bias, eps)
        if activation is not None:
            self.gpu.cast(target, mode=activation)

    def _linear(self, store, name, x, y, bias=False):
        values = store.array(name + ".weight", scratch=self._matrix)
        matrix = self.gpu.upload("matrix", values, rounded=True)
        self.lane.linear(x, matrix, y)
        b = self.gpu.upload("bias", store.array(name + ".bias")) if bias else None
        return self.gpu.cast(y, b)

    def ssl(self, features):
        rows, width = len(features), 1024
        lane, g, f = self.lane, self.gpu, self.teacher
        if features.shape != (999, 160):
            raise ValueError("SSL teacher 需要完整的 20 秒窗口")
        x = lane.tensor("input", (rows, width))
        y = lane.tensor("tmp", x.shape)
        z = lane.tensor("tmp2", x.shape)
        h = lane.tensor("up", (rows, 4096))
        qkv = [lane.tensor(k, x.shape) for k in "qkv"]
        src = g.upload("features", features, rounded=True)
        self._norm(f, "fp.ln", src, src)
        self._linear(f, "fp.proj", src, x, True)

        def residual(scale):
            lane.kernel("ref_skip", (x.size + 255) // 256, 256, x, z, scale, x.size, int(i == 0))

        def ffn(p):
            self._norm(f, p + "_ln", x, y)
            self._linear(f, p + ".up", y, h, True)
            g.cast(h, mode=2)
            self._linear(f, p + ".down", h, z, True)
            residual(0.5)

        for i in range(f.meta("n_layer")):
            p = f"enc.{i}."
            ffn(p + "ffn1")
            self._norm(f, p + "attn_ln", x, y)
            for name, out in zip("qkv", qkv, strict=True):
                self._linear(f, p + "attn." + name, y, out, True)
            dist = g.upload("rel", f.array(p + "attn.dist"), rounded=True)
            g.attention(*qkv, y, dist=dist)
            self._linear(f, p + "attn.o", y, z, True)
            residual(1.0)
            self._norm(f, p + "conv_ln", x, y)
            both = h.view((rows, 2 * width))
            self._linear(f, p + "conv.pw1", y, both)
            g.apply("ref_glu", y.size, both, y, width)
            dw = g.upload("dw", f.array(p + "conv.dw.weight"))
            if dw.shape != (width, 31):
                raise ValueError("SSL 深度卷积维度不匹配")
            g.apply("ref_depth", z.size, y, dw, z, 31, width)
            self._norm(f, p + "conv.dw_ln", z, y, activation=2)
            self._linear(f, p + "conv.pw2", y, z)
            residual(1.0)
            ffn(p + "ffn2")
            self._norm(f, p + "final_ln", x, x, activation=None)
        return lane.read(x)

    def _downsample(self, audio, alloc):
        # 两次下采样后各层的元素数均不超过第一层，复用三块临时显存。
        lane, g, f = self.lane, self.gpu, self.encoder
        buffers = [alloc((len(audio), 64)) for _ in range(3)]
        signal = g.upload("signal", audio[:, None], rounded=True)
        x = buffers[0]

        def conv(p, source, target, stride=1, dilation=1):
            g.conv(source, f.array(p + ".weight"), f.array(p + ".bias"), target, stride, dilation)

        def snake(src, dest, p):
            alpha = g.upload("alpha", f.array(p + ".alpha"))
            inv = g.upload("inv", f.array(p + ".inv_alpha"))
            if alpha.size != src.shape[1] or inv.size != alpha.size:
                raise ValueError("参考编码器 Snake 维度不匹配")
            g.apply("ref_snake", src.size, src, alpha, inv, dest, alpha.size)

        conv("enc.in", signal, x)
        for b, stride in enumerate((2, 4)):
            p = f"enc.b{b}"
            y, z = buffers[1].view(x.shape), buffers[2].view(x.shape)
            for j, dilation in enumerate((1, 3, 9)):
                key = p + f".res{j}"
                snake(x, y, key + ".snake1")
                conv(key + ".conv1", y, z, dilation=dilation)
                snake(z, y, key + ".snake2")
                conv(key + ".conv2", y, z)
                lane.kernel("ref_skip", (x.size + 255) // 256, 256, x, z, 1.0, x.size, 1)
            snake(x, y, p + ".snake")
            x = buffers[0].view((x.shape[0] // stride, x.shape[1] * 2))
            conv(p + ".conv", y, x, stride=stride)
        return x

    def _layer(self, x, p, context):
        lane, g, f = self.lane, self.gpu, self.encoder
        rows, width = x.shape
        h = lane.tensor("moss.tmp", x.shape)
        z = lane.tensor("moss.tmp2", x.shape)
        qkv = lane.tensor("moss.qkv", (rows, 3 * width))
        self._norm(f, p + ".norm1", x, h)
        self._linear(f, p + ".qkv", h, qkv)
        lane.kernel("ref_rotate", (qkv.size + 511) // 512, 256, qkv, width, qkv.size)
        g.attention(qkv, qkv.view((width,), width), qkv.view((width,), 2 * width), h, window=context)
        self._linear(f, p + ".wo", h, z)
        ops.add(lane, z, x, g.upload("scale", f.array(p + ".attn_scale")))
        self._norm(f, p + ".norm2", x, h)
        wide = lane.tensor("moss.wide", (rows, 4 * width))
        self._linear(f, p + ".ffn1", h, wide)
        g.cast(wide, mode=3)
        self._linear(f, p + ".ffn2", wide, z)
        ops.add(lane, z, x, g.upload("scale", f.array(p + ".ffn_scale")))

    def acoustic(self, audio):
        lane, g, f = self.lane, self.gpu, self.encoder
        with lane.scratch() as alloc:
            x = self._downsample(audio, alloc)
            for i, (patch, heads, context, depth) in enumerate(self.stages):
                name = f"stage.{i}"
                rows, width = x.shape
                packed = lane.tensor("moss.pack", (rows // patch, width * patch))
                if rows % patch:
                    raise ValueError("参考帧无法整组打包")
                g.apply("ref_patch", x.size, x, packed, width, patch)
                x = lane.tensor("moss.rows", (rows // patch, heads * 64))
                self._linear(f, name + ".in", packed, x)
                for j in range(depth):
                    self._layer(x, name + f".l{j}", context)
                out = lane.tensor("moss.out", (rows // patch, f.meta("stage.out_dim")[i]))
                x = self._linear(f, name + ".out", x, out)
            return lane.read(x)
