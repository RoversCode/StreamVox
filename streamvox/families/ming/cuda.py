"""Ming 3.0 CUDA 推理，权重在引擎初始化时加载一次。"""

from __future__ import annotations

import numpy as np

from ...backends import voice_kernels as ops
from .flow import _FLOW, _PROJECT, Flow, Noise
from .network import MingNetwork
from .vocoder import MingVocoder
from .weights import to_float


class CudaQwen:
    """文本生成与音频 VAE 共用的分组查询注意力。缓存只在当前句有效。"""

    def __init__(
        self,
        lane,
        weights,
        prefix,
        *,
        layers=24,
        window=None,
        dim=896,
        heads=14,
        kv_heads=2,
        ff=4864,
        scope=None,
        compact=True,
    ):
        self.lane = lane
        self.scope = scope or prefix
        self.window = window
        self.layers = layers
        self.dim, self.heads, self.kv_heads, self.ff = dim, heads, kv_heads, ff
        self.kdim = kv_heads * (dim // heads)
        self.cap = 512 if window is None else 256
        ops.install(lane)
        if compact:
            ops.install_bf16(lane)

        def load(name, *keys):
            values = [weights[prefix + "." + key] for key in keys]
            if not compact or values[0].ndim != 2:
                values = [to_float(v) for v in values]
            lane.weight(self.scope + "." + name, values[0] if len(values) == 1 else np.concatenate(values))

        load("norm", "norm.weight")
        for i in range(layers):
            p = f"layers.{i}."
            load(f"{i}.rms1", p + "input_layernorm.weight")
            load(f"{i}.rms2", p + "post_attention_layernorm.weight")
            for name in ["weight", "bias"]:
                load(f"{i}.qkv." + name, *(p + "self_attn." + c + "_proj." + name for c in "qkv"))
            load(f"{i}.o", p + "self_attn.o_proj.weight")
            load(f"{i}.gu", p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight")
            load(f"{i}.down", p + "mlp.down_proj.weight")
        self.kv = lane.tensor(self.scope + ".cache", (layers, self.cap, self.kdim * 2))
        self.position = lane.tensor(self.scope + ".position", (1,), np.int32)

    def build(self, x):
        lane = self.lane
        n, d = x.shape
        if d != self.dim or (self.window and n + self.window - 1 > self.cap):
            raise ValueError("Qwen2 输入超出 CUDA 缓冲容量")
        y = lane.tensor("qwen.norm", (n, d))
        raw = lane.tensor("qwen.qkv", (n, d + 2 * self.kdim))
        q = lane.tensor("qwen.q", (n, d))
        a = lane.tensor("qwen.a", (n, d))
        gu = lane.tensor("qwen.gu", (n, self.ff * 2))
        h = lane.tensor("qwen.h", (n, self.ff))
        for i in range(self.layers):
            p = f"{self.scope}.{i}."
            ops.norm(lane, x, y, lane[p + "rms1"])
            lane.linear(y, p + "qkv.weight", raw)
            cache = self.kv.view((self.cap, 2 * self.kdim), i * self.cap * 2 * self.kdim)
            ops.attention(
                lane,
                raw,
                q,
                cache,
                a,
                self.position,
                self.heads,
                self.kv_heads,
                self.window,
                bias=lane[p + "qkv.bias"],
                split=True,
            )
            ops.add(lane, lane.linear(a, p + "o", y), x)
            ops.norm(lane, x, y, lane[p + "rms2"])
            lane.linear(y, p + "gu", gu)
            lane.kernel("swiglu", (h.size + 255) // 256, 256, gu, h, self.ff, h.size)
            ops.add(lane, lane.linear(h, p + "down", y), x)
        ops.norm(lane, x, x, lane[self.scope + ".norm"])

    def process(self, rows, offset, head=None):
        lane = self.lane
        n = len(rows)
        if offset < 0 or (self.window is None and offset + n > self.cap):
            raise ValueError("Qwen2 上下文过长")
        if self.window and n > 128:
            return np.concatenate(
                [self.process(rows[i : i + 128], offset + i, head) for i in range(0, n, 128)]
            )
        # 因果注意力保证右侧补齐不会影响任何有效位置。下一步从真实位置续写，
        # 覆盖占位 KV。只缓存少量固定长度，避免每个句长都重新捕获一张图。
        length = n
        if not offset and self.window is None and n > 1:
            length = next(bucket for bucket in (32, 64, 96, 128, 160, 192, 256, 384, 512) if n <= bucket)
        x = lane.tensor(self.scope + ".in", (length, self.dim))
        if length > n:
            padded = np.zeros(x.shape, np.float32)
            padded[:n] = rows
            rows = padded
        lane.write(x, rows)
        lane.write(self.position, np.array([offset], np.int32))
        out = x if head is None else lane.tensor(head + ".out", (length, lane[head].shape[0]))

        def build():
            self.build(x)
            if head is not None:
                lane.linear(x, head, out)

        key = (self.scope, length, head) if length <= 32 or self.window is None else None
        lane.run(key, build)
        return lane.read(out.view((n, out.shape[1])))

    def __call__(self, x, state):
        offset = state.get("offset", 0)
        y = self.process(x[0], offset)
        state["offset"] = offset + len(y)
        return y[None]


_FLOW_KERNELS = r"""
KERNEL void prepare_flow(const float *audio,const float *bias,const float *condition,
                         const float *cbias,const float *times,const int *step,float *out) {
    int i=N*blockIdx.x+T;
    if(i>=6*1024)return;
    int channel=i%1024, pos=(i/1024)%3;
    if(pos==0)out[i]=times[(*step)*1024+channel]+cbias[channel]+(i<3072?condition[channel]:0.f);
    else out[i]=audio[(pos-1)*1024+channel]+bias[channel];
}
KERNEL void update_flow(float *audio,const float *pred,const float *control,const float *noise,int *step,const float *bias) {
    int j=T;
    float dt=control[1+*step];
    float scale=control[0];
    float pos=pred[128+j]+bias[j], neg=pred[320+j]+bias[j];
    audio[64+j]+=dt*(pos+(pos-neg)*scale)+noise[(*step)*64+j];
    __syncthreads();
    if(!j)*step+=1;
}
KERNEL void prepare_project(const float *features,const float *bias,const float *cls,float *out){
    int r=blockIdx.x;
    for(int i=T;i<1024;i+=N){
        out[2048*r+i]=cls[i];
        out[2048*r+1024+i]=features[1024*r+i]+bias[i];
    }
}
KERNEL void unpack_project(const float *features,const float *bias,float *out){
    int r=blockIdx.x;
    for(int i=T;i<896;i+=N)out[896*r+i]=features[r*1792+i]+bias[i];
}
KERNEL void dit_gelu(float *x,const float *bias,int count){
    int i=blockIdx.x*N+T;
    if(i<count){
        float z=x[i]+bias[i%4096];
        x[i]=.5f*z*(1.f+tanhf(.7978845608f*(z+.044715f*z*z*z)));
    }
}
// One warp per 64-dimensional head. The short DiT sequence has only two or three tokens.
KERNEL void dit_attention(const float *x,const float *bias,const float *phase,float *out,int n) {
    int token=blockIdx.x, h=blockIdx.y, d=h*64+T*2;
    int pos=token%n, first=token-pos;
    const float *a=x+token*3072+d;
    float c=phase[pos*64+T],s=phase[pos*64+32+T];
    float l=a[0]+bias[d],r=a[1]+bias[d+1];
    float q0=c*l-s*r,q1=s*l+c*r;
    float key[3],peak=-1.e32f;
    for(int i=0;i<n;i++){
        const float *b=x+(first+i)*3072+1024+d;
        c=phase[i*64+T];s=phase[i*64+32+T];
        l=b[0]+bias[1024+d];r=b[1]+bias[1025+d];
        float score=warp_sum(q0*(l*c-r*s)+q1*(r*c+l*s));
        key[i]=__shfl_sync(0xffffffff,score,0)*.125f;
        peak=fmaxf(peak,key[i]);
    }
    float sum=0.f,o0=0.f,o1=0.f;
    for(int i=0;i<n;i++){
        const float *v=x+(first+i)*3072+2048+d;
        float prob=expf(key[i]-peak);
        sum+=prob;
        o0+=prob*(v[0]+bias[2048+d]);
        o1+=prob*(v[1]+bias[2049+d]);
    }
    out[token*1024+d]=o0/sum;
    out[token*1024+d+1]=o1/sum;
}
"""


class CudaFlow(Flow):
    """复用同一张单步 DiT 图。不同采样步数和 CFG 只更新设备输入。"""

    def __init__(self, weights, lane, compact=True):
        super().__init__(weights)
        self.lane = lane
        if compact:
            ops.install_bf16(lane)

        def convert(value):
            return value if compact and value.ndim == 2 else to_float(value)

        ops.install(
            lane,
            _FLOW_KERNELS,
            (
                "prepare_flow",
                "update_flow",
                "prepare_project",
                "unpack_project",
                "dit_gelu",
                "dit_attention",
            ),
        )
        w = weights.tensors
        for name in (_FLOW, _PROJECT):
            for key in [
                ".x_embedder.weight",
                ".x_embedder.bias",
                ".final_layer.norm_final.weight",
                ".final_layer.linear.weight",
                ".final_layer.linear.bias",
            ]:
                lane.weight(name + key, to_float(w[name + key]))
            lane.weight(name + ".phase", np.concatenate(self.rope[name], axis=1))
            for i in range(8):
                p = f"{name}.blocks.{i}."
                for key in ("norm1.weight", "norm2.weight"):
                    lane.weight(p + key, to_float(w[p + key]))
                for key in ("weight", "bias"):
                    qkv = np.concatenate([w[p + "attn.to_" + part + "." + key] for part in "qkv"])
                    lane.weight(p + "qkv." + key, convert(qkv))
                    for layer in ("attn.to_out.0.", "mlp.ff.0.0.", "mlp.ff.2."):
                        lane.weight(p + layer + key, convert(w[p + layer + key]))
        for key in (
            _FLOW + ".c_embedder.cond_embedder.weight",
            _FLOW + ".c_embedder.cond_embedder.bias",
            _PROJECT + ".word_embedder.weight",
        ):
            lane.weight(key, to_float(w[key]))
        # 检查进入自定义内核的扁平偏置和相位；矩阵和归一化在调用处检查。
        sizes = {_FLOW + ".c_embedder.cond_embedder.bias": 1024, _PROJECT + ".word_embedder.weight": 1024}
        for prefix, positions, width in ((_FLOW, 3, 64), (_PROJECT, 2, 896)):
            sizes[prefix + ".phase"] = positions * 64
            sizes[prefix + ".final_layer.linear.bias"] = width
            sizes[prefix + ".x_embedder.bias"] = 1024
            for i in range(8):
                sizes[f"{prefix}.blocks.{i}.qkv.bias"] = 3072
                sizes[f"{prefix}.blocks.{i}.mlp.ff.0.0.bias"] = 4096
        for name, size in sizes.items():
            if lane[name].size != size or lane[name].dtype != np.float32:
                raise ValueError(f"Ming CUDA 权重 {name} 形状或精度错误")
        self.times = lane.tensor("times", (100, 1024))
        self.control = lane.tensor("control", (101,))
        self.noise = lane.tensor("noise", (100, 64))
        self.step = lane.tensor("step", (1,), np.int32)
        self.cond = lane.tensor("cond", (1, 896))
        self.projected = lane.tensor("projected", (1, 1024))
        self.audio = lane.tensor("audio", (2, 64))

    def _transform(self, name, x):
        lane = self.lane
        n = x.shape[0]
        is_flow = name == _FLOW
        y = lane.tensor("dit.norm", (n, 1024))
        qkv = lane.tensor("dit.qkv", (n, 3072))
        attn = lane.tensor("dit.attn", (n, 1024))
        hidden = lane.tensor("dit.hidden", (n, 4096))
        for i in range(8):
            p = f"{name}.blocks.{i}."
            ops.norm(lane, x, y, lane[p + "norm1.weight"])
            lane.linear(y, p + "qkv.weight", qkv)
            lane.kernel(
                "dit_attention",
                (n, 16),
                32,
                qkv,
                lane[p + "qkv.bias"],
                lane[name + ".phase"],
                attn,
                3 if is_flow else 2,
            )
            lane.linear(attn, p + "attn.to_out.0.weight", y)
            ops.add(lane, y, x, bias=lane[p + "attn.to_out.0.bias"])
            ops.norm(lane, x, y, lane[p + "norm2.weight"])
            lane.linear(y, p + "mlp.ff.0.0.weight", hidden)
            lane.kernel(
                "dit_gelu", hidden.size // 256, 256, hidden, lane[p + "mlp.ff.0.0.bias"], hidden.size
            )
            lane.linear(hidden, p + "mlp.ff.2.weight", y)
            ops.add(lane, y, x, bias=lane[p + "mlp.ff.2.bias"])
        ops.norm(lane, x, y, lane[name + ".final_layer.norm_final.weight"])
        output = lane.tensor("dit.output", (n, 64 if is_flow else 896))
        return lane.linear(y, name + ".final_layer.linear.weight", output)

    def project(self, latents):
        lane = self.lane
        x = latents.reshape(-1, 64)
        n = len(x)
        if n > 64:
            return np.concatenate([self.project(x[i : i + 64]) for i in range(0, n, 64)], axis=1)
        data = lane.tensor("project.in", (n, 64))
        out = lane.tensor("project.out", (n, 896))
        lane.write(data, x)

        def build():
            emb = lane.tensor("project.emb", (n, 1024))
            seq = lane.tensor("project.seq", (n * 2, 1024))
            lane.linear(data, _PROJECT + ".x_embedder.weight", emb)
            lane.kernel(
                "prepare_project",
                n,
                128,
                emb,
                lane[_PROJECT + ".x_embedder.bias"],
                lane[_PROJECT + ".word_embedder.weight"],
                seq,
            )
            result = self._transform(_PROJECT, seq)
            lane.kernel("unpack_project", n, 128, result, lane[_PROJECT + ".final_layer.linear.bias"], out)

        lane.run("project" if n == 1 else None, build)
        return lane.read(out)[None]

    def schedule(self, count):
        if not 1 <= count <= 100:
            raise ValueError("Ming CUDA 流匹配步数超出范围")
        if getattr(self, "_step_count", None) != count:
            dt, times = super().schedule(count)
            self.lane.write(self.times.view(times.shape), times)
            self._step_count = count
            self._dt = dt
        return self._dt

    def _iteration(self):
        lane = self.lane
        audio = lane.tensor("flow.audio", (2, 1024))
        lane.linear(self.audio, _FLOW + ".x_embedder.weight", audio)
        seq = lane.tensor("flow.seq", (6, 1024))
        lane.kernel(
            "prepare_flow",
            24,
            256,
            audio,
            lane[_FLOW + ".x_embedder.bias"],
            self.projected,
            lane[_FLOW + ".c_embedder.cond_embedder.bias"],
            self.times,
            self.step,
            seq,
        )
        pred = self._transform(_FLOW, seq)
        lane.kernel(
            "update_flow",
            1,
            64,
            self.audio,
            pred,
            self.control,
            self.noise,
            self.step,
            lane[_FLOW + ".final_layer.linear.bias"],
        )

    def sample(self, cond, history, schedule, rng, *, cfg, sigma, temperature):
        lane = self.lane
        n = len(schedule)
        if not 0 < n <= 100:
            raise ValueError("Ming CUDA 流匹配步数超出范围")
        noise = rng.draw((1, 64))
        shifts = rng.draw((n, 64))
        shifts *= sigma * np.sqrt(temperature * np.abs(schedule))[:, None]
        lane.write(self.cond, cond.reshape(1, 896))
        lane.write(self.audio, np.concatenate([history.reshape(1, 64), noise]))
        lane.write(self.step, np.zeros(1, np.int32))
        lane.write(self.control.view((1 + n,)), np.concatenate(([cfg], schedule)))
        lane.write(self.noise.view((n, 64)), shifts)
        lane.linear(self.cond, _FLOW + ".c_embedder.cond_embedder.weight", self.projected)
        for _ in range(n):
            lane.run("velocity", self._iteration)
        return lane.read(self.audio.view((1, 1, 64), 64))


class CudaMingVocoder(MingVocoder):
    def __init__(self, weights, lane):
        super().__init__(weights)
        self.decoder = CudaQwen(lane, weights.tensors, "audio.decoder.decoder", window=64, compact=False)
        self.head = "audio.decoder.head.out"
        lane.weight(self.head, weights[self.head + ".weight"])

    def _spectrum(self, x):
        position = self.state.get("offset", 0)
        spectrum = self.decoder.process(x, position, self.head)
        self.state["offset"] = position + len(x)
        return spectrum + self.w[self.head + ".bias"]

    def warmup(self):
        self.reset()
        # 首块 / 后续两帧 / 稳态四帧。只预热常用块，尾块按实际长度运行。
        for n in (2, 2, 4):
            self._spectrum(np.zeros((4 * n - (0 if self.state else 2), 896), np.float32))
        self.reset()


class CudaMing(MingNetwork):
    def __init__(self, root, device, n_ctx):
        super().__init__(root, False, n_ctx)
        self.lane = device.main
        compact = device.precision.value != "strict_fp32"
        self.compact = compact
        self.backbone = CudaQwen(device.main, self.w.tensors, "model.model", compact=compact)
        self.flow = CudaFlow(self.w, device.main, compact=compact)
        self.vocoder = CudaMingVocoder(self.w, device.codec)
        self._encoders = {}

    def _prompt_transformer(self, prefix, x, layers=24):
        if prefix not in self._encoders:
            self._encoders[prefix] = CudaQwen(
                self.lane, self.w.tensors, prefix, layers=layers, window=64, compact=self.compact
            )
        return self._encoders[prefix](x, {})

    def warmup(self):
        zeros = np.zeros((1, 1, 64), np.float32)
        self.backbone.process(np.zeros((160, 896), np.float32), 0)
        h = self.backbone(self.flow.project(zeros), {})
        self.flow.sample(
            h, zeros, self.flow.schedule(10), Noise(self.w, 0), cfg=2.0, sigma=0.25, temperature=0.0
        )
