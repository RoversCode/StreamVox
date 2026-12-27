# Adapted from Zyphra ZONOS3-Mini models/codec_decoder.py, MIT.
# Copyright (c) 2026 Zyphra, Inc. See third_party/licenses/zonos3-mini-MIT.txt.
"""ZAC CUDA 解码器。卷积和局部注意力保留在设备，复用双窗 iSTFT 与重采样器。"""

from __future__ import annotations

import numpy as np

from ...backends import voice_kernels as ops
from ...backends.voice_cuda import has_fft
from .vocoder import ZonosVocoder

_ZAC = r"""
KERNEL void spectrum(const float *x,const float *bias,double *out,int bins,int rows,int count,float cap) {
    int i=blockIdx.x*N+T;
    if(i>=count)return;
    double re=0.,im=0.;
    if(i<rows*bins){
        int j=i%bins,r=i/bins;
        x+=r*2*bins;
        double mag=exp(double(fminf(cap,x[j]+bias[j])))/(2*(bins-1));
        double phase=double(x[bins+j]+bias[bins+j]);
        double s,c;
        sincos(phase,&s,&c);
        re=mag*c;im=(j>0 && j<bins-1)?mag*s:0.;
    }
    out[2*i]=re;out[2*i+1]=im;
}
KERNEL void sem_embed(const int *codes,const float *table,const float *bias,float *x) {
    int i=blockIdx.x*N+T;
    x[i]=table[codes[(i/768)*10]*768+i%768]+bias[i%768];
}
KERNEL void res_embed(const int *codes,const float *table,const float *bias,const float *dropped,float *x){
    int i=blockIdx.x*N+T,j=i%1024;
    float a=x[i]+bias[j];
    for(int k=0;k<9;k++){
        int id=codes[(i/1024)*10+1+k];
        a+=id<0?-dropped[1024*k+j]:table[(k*4096+id)*1024+j];
    }
    x[i]=a;
}
// Pointwise layers on both sides of a causal, seven-tap depthwise convolution.
KERNEL void depthwise(const float *x,float *y,const float *w,const float *b,float *past,
                      const int *position,int n) {
    int i=blockIdx.x*N+T;
    float hist[7];
    for(int j=0;j<6;j++)hist[j]=*position?past[j*768+i]:0.f;
    for(int r=0;r<n;r++){
        hist[6]=x[r*768+i];
        float v=0.f;
        #pragma unroll
        for(int j=0;j<7;j++)v+=w[i*7+j]*hist[j];
        y[r*768+i]=v+b[i];
        for(int j=0;j<6;j++)hist[j]=hist[j+1];
    }
    for(int j=0;j<6;j++)past[j*768+i]=hist[j];
}
KERNEL void activate_zac(float *x,const float *bias,int d,int count){
    int i=blockIdx.x*N+T;
    if(i<count)x[i]=gelu(x[i]+(bias?bias[i%d]:0.f));
}
KERNEL void unpatch(const float *x,float *y,int d){
    int i=blockIdx.x*N+T,r=i/d,j=i%d;
    y[i]=x[(r/2)*2*d+2*j+(r%2)];
}
"""


class CudaZac(ZonosVocoder):
    def __init__(self, path, host, lane):
        self.lane = lane
        super().__init__(path, host)
        self.use_fft = has_fft()
        self.position = lane.tensor("zac.position", (1,), np.int32)
        ops.install(
            lane, _ZAC, ("sem_embed", "res_embed", "depthwise", "activate_zac", "unpatch", "spectrum")
        )

    def _load_weights(self, f, host):
        lane = self.lane
        for name in f.tensors:
            if name in host or name.startswith("res."):
                continue
            lane.weight(name, f.array(name).astype(np.float32, copy=False))
        self.biases = [f.array(f"head.out.{i}.bias").astype(np.float32) for i in range(2)]
        for i, bias in enumerate(self.biases):
            if bias.shape != ((738, 2210)[i],):
                raise ValueError("ZAC 频谱偏置形状不符")
        res = np.stack([f.array(f"res.{i}.table") for i in range(9)])
        lane.weight("res.table", res.astype(np.float32, copy=False))
        lane.weight(
            "res.dropped", np.stack([f.array(f"res.{i}.bias") for i in range(9)]).astype(np.float32)
        )
        lane.weight(
            "res.bias", f.array("res.bias").astype(np.float32, copy=False) + f.array("sem_head.out.bias")
        )
        for name, shape in {
            "sem.table": (4096, 768),
            "sem.bias": (768,),
            "res.table": (9, 4096, 1024),
            "res.bias": (1024,),
        }.items():
            if lane[name].shape != shape:
                raise ValueError(f"ZAC {name} 形状不符")
        if [s[3] for s in self.stages] != [2, 2, 2, 2, 1] or any(not 0 < s[2] <= 480 for s in self.stages):
            raise ValueError("ZAC stage 结构不符")

    def _norm_cuda(self, p, x, y, eps):
        lane = self.lane
        ops.norm(lane, x, y, lane[p + ".weight"], lane[p + ".bias"], eps)

    def _ffn(self, x, y, p, q, scale=None):
        lane = self.lane
        d = lane[p + ".weight"].shape[0]
        h = lane.tensor("zac.ff", (x.shape[0], d))
        lane.linear(y, p + ".weight", h)
        bias = lane[p + ".bias"] if scale is None else None
        if bias and bias.size != d:
            raise ValueError(f"ZAC {p} 偏置形状不符")
        lane.kernel("activate_zac", (h.size + 255) // 256, 256, h, bias, d, h.size)
        lane.linear(h, q + ".weight", y)
        ops.add(lane, y, x, weight=scale, bias=lane[q + ".bias"] if scale is None else None)

    def _conv(self, p, x):
        lane = self.lane
        y = lane.tensor("zac.conv", x.shape)
        past = lane.tensor(p + ".past", (6, 768))
        dw = lane[p + ".dw.weight"]
        bias = lane[p + ".dw.bias"]
        if x.shape[1] != 768 or dw.shape != (768, 7) or bias.size != 768:
            raise ValueError("ZAC 深度卷积维度不符")
        lane.kernel("depthwise", 6, 128, x, y, dw, bias, past, self.position, x.shape[0])
        self._norm_cuda(p + ".norm", y, y, self.conv_eps)
        self._ffn(x, y, p + ".pw1", p + ".pw2")

    def _transform(self, p, x, heads, context, stride):
        lane = self.lane
        n, d = x.shape
        y = lane.tensor("zac.norm", (n, d))
        qkv = lane.tensor("zac.qkv", (n, 3 * d))
        q = lane.tensor("zac.q", (n, d))
        attn = lane.tensor("zac.a", (n, d))
        cache = lane.tensor(p + ".kv", (context + 32 * stride, 2 * d))
        self._norm_cuda(p + ".norm1", x, y, self.ln_eps)
        lane.linear(y, p + ".qkv.weight", qkv)
        ops.attention(lane, qkv, q, cache, attn, self.position, heads, heads, context, stride=stride)
        lane.linear(attn, p + ".wo.weight", y)
        ops.add(lane, y, x, weight=lane[p + ".attn_scale"])
        self._norm_cuda(p + ".norm2", x, y, self.ln_eps)
        self._ffn(x, y, p + ".ffn1", p + ".ffn2", lane[p + ".ffn_scale"])

    def _build(self, codes, out, waves):
        lane = self.lane
        n = codes.shape[0]
        x = lane.tensor("zac.x", (n, 768))
        lane.kernel("sem_embed", x.size // 256, 256, codes, lane["sem.table"], lane["sem.bias"], x)
        for i in range(self.sem_depth):
            self._conv(f"sem_head.{i}", x)
        y = lane.tensor("zac.res", (n, 1024))
        lane.linear(x, "sem_head.out.weight", y)
        lane.kernel(
            "res_embed",
            y.size // 256,
            256,
            codes,
            lane["res.table"],
            lane["res.bias"],
            lane["res.dropped"],
            y,
        )
        stride = 1
        for idx, (heads, layers, context, patch, dim) in enumerate(self.stages):
            p = f"stage.{idx}"
            x = lane.tensor("zac.x", (n, heads * 64))
            lane.linear(y, p + ".in.weight", x)
            for i in range(layers):
                self._transform(f"{p}.l{i}", x, heads, context, stride)
            if dim:
                y = lane.tensor("zac.out", (n, dim))
                lane.linear(x, p + ".out.weight", y)
            if patch == 2:
                if not dim or dim % 256:
                    raise ValueError("ZAC 分帧维度不符")
                stride *= patch
                n *= patch
                x = lane.tensor("zac.patch", (n, dim // 2))
                lane.kernel("unpatch", x.size // 128, 128, y, x, dim // 2)
                y = x
        for i in range(self.head_depth):
            self._conv(f"head.{i}", x)
        self._norm_cuda("head.norm", x, x, self.conv_eps)
        for i, result in enumerate(out):
            lane.linear(x, f"head.out.{i}.weight", result)
            if self.use_fft:
                fft = waves[i]
                bins = result.shape[1] // 2
                spec = lane.tensor(f"zac.spectrum.{i}", (fft.shape[0], bins), np.complex128)
                lane.kernel(
                    "spectrum",
                    (spec.size + 255) // 256,
                    256,
                    result,
                    lane[f"head.out.{i}.bias"],
                    spec,
                    bins,
                    n,
                    spec.size,
                    float(self.head.max_log_mag),
                )
                lane.irfft(spec, fft)

    def _decode(self, codes, offset):
        n = len(codes)
        if n > 32 or offset < 0 or offset + n > 32768:
            raise ValueError("ZAC 分块超过 CUDA 工作区容量")
        lane = self.lane
        ids = lane.tensor("zac.ids", (n, 10), np.int32)
        lane.write(ids, codes)
        lane.write(self.position, np.asarray([offset], np.int32))
        heads = [lane.tensor(f"zac.out.{i}", (n * 16, d)) for i, d in enumerate((738, 2210))]
        batch = 1 << (n * 16 - 1).bit_length()
        waves = (
            [lane.tensor(f"zac.fft.{i}", (batch, d), np.float64) for i, d in enumerate((736, 2208))]
            if self.use_fft
            else []
        )
        lane.run(n if n <= 9 or n in (16, 32) else None, lambda: self._build(ids, heads, waves))
        if self.use_fft:
            frames = [lane.read(wave.view((n * 16, wave.shape[1]))) for wave in waves]
            return self.resampler.push(self.head.push_frames(frames))
        y = [lane.read(head) + bias for head, bias in zip(heads, self.biases, strict=True)]
        return self.resampler.push(self.head.push(*y))

    def warmup(self):
        self.reset()
        for n in (9, 2, 4):
            self._decode(np.zeros((n, 10), np.int32), 0)
        self.reset()
