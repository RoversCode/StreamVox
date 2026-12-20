"""Frozen v3.0 quantization used only to replay the former engineering baseline."""

import mlx.core as mx
from streamvox.backends.apple.voice_transformer import _linear, _matrices


class MixedPrecision:
    def _layer(self, w, probe):
        def norm(name):
            return mx.array(w[name]).astype(mx.float16) if name in w else None

        # S2 的注意力和高频执行的前馈层分别按误差选位宽。Breeze 的
        # Qwen3 主干保留原 Q8_0，深度解码使用 4 位投影和原始输出头。
        attn_bits = 8 if self.backbone else 4
        out_bits = 3 if not (self.backbone or self.traditional) else attn_bits
        ffn_bits = attn_bits if self.backbone or self.is_depth else 3
        # S2 每帧执行九次的快速网络使用较宽的前馈分组。语义主干只在
        # 下投影使用宽分组，两者的注意力都保留细分组。
        s2 = not (self.is_depth or self.backbone)
        up_group = 128 if s2 and self.traditional else 64
        down_group = 128 if s2 else 64
        layer = [
            norm("attn_norm"),
            ([w["attn_q"], w["attn_k"], w["attn_v"]], attn_bits, 64),
            norm("attn_q_norm"),
            norm("attn_k_norm"),
            ([w["attn_output"]], out_bits, 64),
            norm("ffn_norm"),
            ([w["ffn_gate"], w["ffn_up"]], ffn_bits, up_group),
            ([w["ffn_down"]], ffn_bits, down_group),
        ]
        projections = (1, 4, 6, 7)
        if probe is None:
            for index in projections:
                layer[index] = _matrices(*layer[index])
        else:
            # 逐层用合成输入估计通道强度，较活跃的通道在分组拟合时权重更高。
            # 使用刚打包的权重推进下一层，不用预先驻留整份原始网络。
            prepared = []

            def calibrate(value, spec):
                power = mx.mean(mx.square(value.astype(mx.float32)), axis=(0, 1))
                importance = mx.maximum(power / mx.maximum(mx.mean(power), 1e-12), 1e-4) ** 0.65
                packed = _matrices(*spec, importance=importance)
                prepared.append(packed)
                return _linear(value, packed)

            probe, _, _ = self._block(probe, layer, 0, project=calibrate)
            mx.async_eval(probe, prepared)
            for index, packed in zip(projections, prepared, strict=True):
                layer[index] = packed
        return tuple(layer), probe
