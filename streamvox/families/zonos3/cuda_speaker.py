# Adapted from Zyphra ZONOS3-Mini models/speaker_encoder.py, MIT.
# Copyright (c) 2026 Zyphra, Inc. See third_party/licenses/zonos3-mini-MIT.txt.
"""MECT-B2 的 CUDA 特征网络。保留上游重采样、滤波器组及原始声纹尺度。"""

from __future__ import annotations

import numpy as np

from ...backends import voice_kernels as ops
from .speaker import _BLOCKS, SpeakerEncoder

_SPEAKER = r"""
// Inputs and outputs are [time, frequency, channel] to avoid transposing between
// the residual convolutions and the temporal mixers. Pad the 3x3 filter by one.
KERNEL void spk_conv(const float *x,const float *w,float *y,int t,int f,int c,
                     int d,int depth,int st,int sf,int count) {
    int i=blockIdx.x*N+T;
    if(i>=count)return;
    int a=i%d,col=i/d,of=(f+sf-1)/sf,j=col%of*sf,r=col/of*st;
    int ch=a/(d/(c/depth))*depth;
    float sum=0.f;
    for(int u=-1;u<=1;u++)for(int v=-1;v<=1;v++){
        if(j+u<0||j+u>=f||r+v<0||r+v>=t)continue;
        const float *src=x+((r+v)*f+j+u)*c+ch;
        const float *filter=w+((a*3+u+1)*3+v+1)*depth;
        for(int k=0;k<depth;k++)sum+=src[k]*filter[k];
    }
    y[i]=sum;
}
KERNEL void spk_slice(const float *x,float *y,int f,int c,int st,int sf,int count){
    int i=blockIdx.x*N+T;
    if(i<count){
        int of=(f+sf-1)/sf;
        y[i]=x[(i/c/of*st*f+i/c%of*sf)*c+i%c];
    }
}
KERNEL void spk_bn(float *x,const float *bias,const float *scale,const float *shift,
                   const float *skip,int relu,int d,int count){
    int i=N*blockIdx.x+T;
    if(i<count){
        int k=i%d;
        float z=(x[i]+(bias?bias[k]:0.f))*scale[k]+shift[k];
        x[i]=(relu?fmaxf(0.f,z):z)+(skip?skip[i]:0.f);
    }
}
KERNEL void spk_pos(const float *x,const float *w,const float *bias,const float *scale,
                    const float *shift,float *y,int width,int n){
    int i=N*blockIdx.x+T;
    if(i>=n*64)return;
    int j=i%64,start=i/64-width/2;
    float a=0.f;
    for(int k=max(0,-start);k<min(n-start,width);k++)a+=x[(start+k)*64+j]*w[j*width+k];
    y[i]=gelu((a+bias[j])*scale[j]+shift[j]);
}
// Four bidirectional heads of width 16. The recording is capped at 60 seconds.
KERNEL void spk_attend(const float *x,const float *bias,float *out) {
    __shared__ float prob[6000];
    __shared__ float sums[128];
    int t=blockIdx.x,n=gridDim.x,h=blockIdx.y,d=h*16+T%16;
    float q=(x[t*192+d]+bias[d])*.25f;
    float peak=-1.e32f;
    for(int j=T/16;j<n;j+=N/16){
        float a=q*(x[j*192+64+d]+bias[64+d]);
        unsigned mask=__activemask();
        for(int i=8;i;i>>=1)a+=__shfl_down_sync(mask,a,i,16);
        if(!(T%16)){prob[j]=a;peak=fmaxf(peak,a);}
    }
    peak=block_max(peak);
    float denom=0.f;
    for(int j=T;j<n;j+=N){
        float p=expf(prob[j]-peak);
        denom+=p;
        prob[j]=p;
    }
    denom=block_sum(denom);
    float y=0.f;
    for(int j=T/16;j<n;j+=N/16)y+=prob[j]*(x[j*192+128+d]+bias[128+d]);
    sums[T]=y;
    __syncthreads();
    if(T<16){
        for(int j=16;j<128;j+=16)y+=sums[T+j];
        out[t*64+d]=y/denom;
    }
}
INLINE float approx_gelu(float x){return .5f*x*(1.f+tanhf(.7978845608f*(x+.044715f*x*x*x)));}
KERNEL void spk_moe(const float *gate,const float *experts,float *y) {
    int r=blockIdx.x;
    gate+=r*4;
    float peak=fmaxf(fmaxf(gate[0],gate[1]),fmaxf(gate[2],gate[3]));
    float denom=0.f,z=0.f;
    for(int i=0;i<4;i++){
        float p=expf(gate[i]-peak);
        z+=p*approx_gelu(experts[256*r+i*64+T]);
        denom+=p;
    }
    y[r*64+T]=approx_gelu(z/denom);
}
KERNEL void spk_residual(float *state,const float *y,const float *expansion,const float *bias,
                         float *sum,const float *weight,int stride,int first) {
    int i=blockIdx.x*N+T,c=i%2560,j=i/2560/stride*2560+c;
    float a=state[i]+(y[j]+(expansion[j]+bias[c]));
    state[i]=a;
    if(weight)sum[i]=(first?0.f:sum[i])+weight[c]*a;
}
"""


class CudaSpeaker(SpeakerEncoder):
    def __init__(self, path, host, lane):
        super().__init__(path, host)
        self.lane = lane
        if self.heads != 4 or self.mels.shape[0] != 80:
            raise ValueError("MECT-B2 需要 80 个梅尔频带和 4 个注意力头")
        ops.install(
            lane,
            _SPEAKER,
            ("spk_conv", "spk_slice", "spk_bn", "spk_pos", "spk_attend", "spk_moe", "spk_residual"),
        )
        for name, value in self.t.items():
            if not name.startswith("fe.") or ".attn." in name and ".attn.o." not in name:
                continue
            if name == "fe.head.conv.weight":
                value = value.transpose(0, 2, 3, 1)
            elif value.ndim == 4 and name.endswith(".weight"):
                value = value.reshape(value.shape[0], -1)
            lane.weight(name, value)
        for stage, blocks in enumerate(_BLOCKS, 1):
            for i in range(len(blocks)):
                p = f"fe.b{stage}.{i}.attn."
                for key in ("weight", "bias"):
                    lane.weight(p + "qkv." + key, np.concatenate([self.t[p + k + "." + key] for k in "qkv"]))
        self.t = {k: v for k, v in self.t.items() if not k.startswith("fe.")}

    def _conv_cuda(self, x, t, f, p, out, st=1, sf=1):
        lane = self.lane
        w = lane[p]
        c = x.shape[1]
        d, kh, kw, depth = w.shape
        if (kh, kw) != (3, 3) or c % depth or d % (c // depth) or x.shape[0] != t * f:
            raise ValueError(f"{p} 分组卷积形状错误")
        rows = ((t + st - 1) // st) * ((f + sf - 1) // sf)
        y = out.view((rows, d))
        lane.kernel("spk_conv", (y.size + 255) // 256, 256, x, w, y, t, f, c, d, depth, st, sf, y.size)
        return y

    def _bn_cuda(self, x, p, bias=None, *, relu=False, residual=None):
        lane = self.lane
        d = x.shape[1]
        scale, shift = lane[p + ".scale"], lane[p + ".shift"]
        if (
            scale.size != d
            or shift.size != d
            or bias
            and bias.size != d
            or residual
            and residual.shape != x.shape
        ):
            raise ValueError(f"{p} 批归一化形状不符")
        lane.kernel(
            "spk_bn", (x.size + 255) // 256, 256, x, bias, scale, shift, residual, int(relu), d, x.size
        )
        return x

    def _mixer_cuda(self, y, p, buf, tmp, expansion):
        lane = self.lane
        n = y.shape[0]
        h = buf.view((n, 64))
        aux = tmp.view((n, 64))
        z = expansion.view((n, 64))

        def norm(name):
            ops.norm(lane, h, h, lane[p + name + ".weight"], lane[p + name + ".bias"], self.ln_eps)

        def residual(name):
            lane.linear(z, p + name + ".weight", aux)
            ops.add(lane, aux, h, bias=lane[p + name + ".bias"])

        lane.linear(y, p + "rproj.weight", h)
        zero = lane[p + "rproj.bias"]
        if zero.size != 64:
            raise ValueError("MECT 投影偏置错误")
        # The projected bias must precede normalization.
        lane.kernel("add", (h.size + 255) // 256, 256, None, h, None, zero, 64, h.size)
        norm("rproj.ln")
        pos = p + "pos."
        w = lane[pos + "dw.weight"]
        b = [lane[pos + k] for k in ("dw.bias", "bn.scale", "bn.shift")]
        if w.shape[0] != 64 or any(a.size != 64 for a in b):
            raise ValueError("MECT 位置编码形状错误")
        lane.kernel("spk_pos", (h.size + 255) // 256, 256, h, w, *b, z, w.shape[1], n)
        residual("pos.pw")
        qkv = tmp.view((n, 192))
        lane.linear(h, p + "attn.qkv.weight", qkv)
        bias = lane[p + "attn.qkv.bias"]
        if bias.size != 192:
            raise ValueError("MECT 注意力偏置错误")
        lane.kernel("spk_attend", (n, 4), 128, qkv, bias, z)
        residual("attn.o")
        norm("ln1")
        probs = tmp.view((n, 4))
        experts = tmp.view((n, 256), n * 4)
        lane.linear(h, p + "moe.gate.weight", probs)
        lane.linear(h, p + "moe.experts.weight", experts)
        lane.kernel("spk_moe", n, 64, probs, experts, z)
        residual("ffn_out")
        norm("ln2")
        return lane.linear(h, p + "eproj.weight", expansion.view(y.shape))

    def __call__(self, pcm):
        feats = self._frontend(pcm)
        lane = self.lane
        frames = len(feats)
        if not 0 < frames <= 6000:
            raise ValueError("MECT 参考语音帧数超出范围")
        with lane.scratch() as alloc:
            work = alloc((frames * 80, 128))
            middle = alloc(work.shape)
            outputs = alloc(work.shape), alloc(work.shape)
            state = alloc((frames, 2560))
            dense = alloc(state.shape)
            features = work.view((frames * 80, 1))
            lane.write(features, feats.reshape(-1, 1))
            x = self._conv_cuda(features, frames, 80, "fe.head.conv.weight", state)
            if x.shape[1] != 32:
                raise ValueError("MECT 前端通道数错误")
            self._bn_cuda(x, "fe.head.bn", lane["fe.head.conv.bias"])
            f = 80
            for stage, blocks in enumerate(_BLOCKS, 1):
                for block, (depth, sf, st) in enumerate(blocks):
                    p = f"fe.b{stage}.{block}."
                    t = frames
                    x = state.view((t * f, 2560 // f))
                    for j in range(depth):
                        q = p + f"cnn.{j}."
                        dt, df = (1, 1) if j else (st, sf)
                        z = self._conv_cuda(x, t, f, q + "conv1", work, dt, df)
                        t = (t + dt - 1) // dt
                        f = (f + df - 1) // df
                        a = middle.view(z.shape)
                        lane.linear(z, q + "pw1.weight", a)
                        self._bn_cuda(a, q + "bn1", lane[q + "pw1.bias"], relu=True)
                        z = self._conv_cuda(a, t, f, q + "conv2", work)
                        y = outputs[j % 2].view(z.shape)
                        lane.linear(z, q + "pw2.weight", y)
                        if not j:
                            shortcut = q + "sc.weight"
                            d = x.shape[1]
                            if df > 1 or dt > 1:
                                short = work.view((t * f, d))
                                lane.kernel(
                                    "spk_slice",
                                    (short.size + 255) // 256,
                                    256,
                                    x,
                                    short,
                                    f * df,
                                    d,
                                    dt,
                                    df,
                                    short.size,
                                )
                                x = short
                            x = lane.linear(x, shortcut, middle.view(y.shape))
                            self._bn_cuda(x, q + "sc.bn")
                        x = self._bn_cuda(y, q + "bn2", lane[q + "pw2.bias"], relu=True, residual=x)
                    if stage < 4:
                        x = lane.linear(x, p + "reduce.weight", work.view((t * f, 2560 // f)))
                        self._bn_cuda(x, p + "reduce.bn", lane[p + "reduce.bias"])
                    y = x.view((t, 2560))
                    expansion = outputs[depth % 2]
                    z = self._mixer_cuda(
                        y, p, outputs[(depth - 1) % 2] if stage < 4 else work, middle, expansion
                    )
                    weight = (
                        lane["fe.dense_w"].view((2560,), (stage - 1) * 2560)
                        if block == len(blocks) - 1
                        else None
                    )
                    bias = lane[p + "eproj.bias"]
                    if bias.size != 2560:
                        raise ValueError("MECT 投影形状错误")
                    lane.kernel(
                        "spk_residual",
                        state.size // 256,
                        256,
                        state,
                        y,
                        z,
                        bias,
                        dense,
                        weight,
                        st,
                        int(stage == 1),
                    )
            result = lane.read(dense)
        return self._pool(result)
