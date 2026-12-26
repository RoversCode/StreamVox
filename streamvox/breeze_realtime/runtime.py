"""Instance-local acceleration for the opt-in Apple bundle."""

from __future__ import annotations

from ..families.breeze.family import BreezeTTS2GGUFFamily
from ..families.registry import FamilyRegistry
from . import VARIANT
from .affine import decode, paired_projection, single_projection


def paired_step(model, x, offsets, caches, masks):
    """Batch both guidance projections but keep each prompt's positions and KV history."""
    import mlx.core as mx

    updated = [[], []]
    for i, (pre, qkv, qn, kn, out, post, gate, down) in enumerate(model.layers):
        projected = paired_projection(mx.fast.rms_norm(x, pre, model.eps), qkv)
        rows = []
        for b in range(2):
            y, k, v = model._attention(
                projected[b : b + 1], qn, kn, offsets[b], caches[b][2 * i : 2 * i + 2], masks[b]
            )
            rows.append(y)
            updated[b].extend((k, v))
        x = x + paired_projection(mx.concatenate(rows), out)
        ff = paired_projection(mx.fast.rms_norm(x, post, model.eps), gate)
        x = x + paired_projection(model.activation(ff), down)
    h = mx.fast.rms_norm(x, model.norm, model.eps)
    logits = mx.concatenate([model.logits(h[b : b + 1]) for b in range(2)])
    return h, logits, updated


def _enable_projections(stage):
    import mlx.core as mx

    model = stage.model
    if model.dtype != mx.float16 or not all(
        len(layer[j]) == 3 and layer[j][1].dtype == mx.float16 for layer in model.layers for j in (1, 4, 6, 7)
    ):
        raise ValueError("Breeze realtime 需要独立的量化 MLX 投影")

    def step(x, offset, kv, mask):
        h, updated = decode(model, x, offset, kv, mask, single_projection)
        return h, model.logits(h), updated

    stage._step = mx.compile(step)
    stage._paired = mx.compile(lambda x, ofs, kv, masks: paired_step(model, x, ofs, kv, masks))


class _RealtimeFamily(BreezeTTS2GGUFFamily):
    def load_runtime(self, request):
        from .depth import DepthModel

        runtime = super().load_runtime(request)
        try:
            runtime._apple_worker.call(_enable_projections, runtime._backbone_stage)
            depth = runtime._depth_stage
            depth.model = DepthModel(depth.model)
            runtime.runtime_info.metadata.update(
                variant=VARIANT, weight_precision="mlx-affine-8/6/4", cfg_paired="true"
            )
            return runtime
        except BaseException:
            runtime.shutdown()
            raise


def realtime_registry() -> FamilyRegistry:
    registry = FamilyRegistry()
    registry.register(_RealtimeFamily())
    return registry
