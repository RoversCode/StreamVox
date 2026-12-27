"""按需载入 ZONOS3 的声纹、参考码或预设。"""

from __future__ import annotations

import numpy as np

from ...assets import zonos3
from ...assets.prompt_audio import compute_prompt_audio_sha256
from ...assets.voice_bundle import VoiceProfile
from ...paths import get_default_model_root
from ..embedding import speaker_vectors
from .reference import ReferenceEncoder, validate_codes


def slerp(a, b, ratio):
    """在两个声纹方向间作球面插值，保留端点原来的模长。"""
    if ratio in (0, 1):
        return (a, b)[int(ratio)]
    dot = (a / np.linalg.norm(a)) @ (b / np.linalg.norm(b))
    angle = np.arccos(np.clip(dot, -1, 1))
    if angle < 1e-6:
        return (1 - ratio) * a + ratio * b
    if np.pi - angle < 1e-6:
        raise ValueError("两个声纹方向相反，无法进行球面插值")
    return (np.sin((1 - ratio) * angle) * a + np.sin(ratio * angle) * b) / np.sin(angle)


def _assets(runtime, names):
    missing = [name for name in names if name not in runtime.optional_assets]
    if missing:
        # 指定本地模型目录时不隐式联网，也不向只读部署目录写入。
        local = runtime.ckpt.parent.parent.resolve() != get_default_model_root().resolve()
        zonos3.ensure(runtime.ckpt, missing, offline=local)
        runtime.optional_assets.update(missing)


def _preset(runtime, name, mode):
    filename = zonos3.preset_file(name, mode)
    # 预设很小，首次读取时检查固定摘要，后续直接复用数组。
    if filename not in runtime.reference_cache:
        local = runtime.ckpt.parent.parent.resolve() != get_default_model_root().resolve()
        (path,) = zonos3.ensure(runtime.ckpt, [filename], offline=local)
        runtime.reference_cache[filename] = (
            validate_codes(path) if mode == "reference" else speaker_vectors(path)
        )
    return runtime.reference_cache[filename]


def _blend_source(runtime, value):
    if isinstance(value, VoiceProfile):
        if value.model != runtime.model_name:
            raise ValueError("speaker_blend 仅接受 ZONOS3 音色")
        value = value.prompt_arrays.get("speaker_embedding")
    if isinstance(value, str) and not value.lower().endswith((".npy", ".npz")):
        return _preset(runtime, value, "embedding")
    return speaker_vectors(value)


class VoiceModes:
    modes = ("embedding", "reference")
    supports_reference_codes = True
    presets = tuple(zonos3.PRESETS)

    def resolve_mode(self, mode, settings):
        named = settings.pop("speaker_mode")
        if mode is not None and named is not None and mode != named:
            raise ValueError("mode 和 speaker_mode 不能冲突")
        mode = named if mode is None else mode
        if mode is not None and mode not in self.modes:
            raise ValueError(f"不支持的 ZONOS3 speaker_mode {mode!r}")
        if settings["speaker_reference_codes"] is not None:
            if mode == "embedding":
                raise ValueError("speaker_reference_codes 只能用于 reference 模式")
            mode = "reference"
        return mode or "auto"

    def encode_reference(self, runtime, pcm):
        _assets(runtime, zonos3.ENCODERS)
        root = runtime.ckpt / "gguf"
        if runtime._gpu is not None:
            from .cuda_reference import CudaReference

            with CudaReference(root, runtime._gpu.index) as encoder:
                return encoder.encode(pcm)

        def run():
            metal = runtime.network.ops.metal
            try:
                return ReferenceEncoder(root, metal).encode(pcm)
            finally:
                if metal:
                    runtime.network.ops.xp.clear_cache()

        return runtime.call(run)

    def reference_codes(self, runtime, pcm):
        digest = compute_prompt_audio_sha256(pcm, runtime.sample_rate)
        cache = runtime.reference_cache
        if digest not in cache:
            codes = validate_codes(self.encode_reference(runtime, pcm))
            keys = [key for key in cache if not key.startswith("gguf/")]
            if len(keys) >= 8:
                del cache[keys[0]]
            cache[digest] = codes
        return cache[digest].copy()

    def voice_inputs(self, runtime, voice, mode, options):
        has_voice = not voice.prompt_meta.get("design")
        if mode == "auto":
            mode = voice.prompt_meta.get("speaker_mode", "embedding")
        if mode not in self.modes:
            raise ValueError("音色包含无效的 speaker_mode")
        preset = options.pop("preset")
        blend = options.pop("speaker_blend")
        codes = options.get("speaker_reference_codes")
        direct = options.get("speaker_embedding")
        if (
            sum((has_voice, direct is not None, preset is not None, blend is not None, codes is not None))
            > 1
        ):
            raise ValueError(
                "voice、speaker_embedding、preset、speaker_blend 和 speaker_reference_codes 只能指定一个"
            )
        if mode == "reference":
            if blend is not None or direct is not None:
                raise ValueError("reference 模式不能使用 speaker_embedding 或 speaker_blend")
            if options["controls_cfg_scale"] != 1:
                raise ValueError("controls_cfg_scale 需要 embedding 模式")
            for key, value in options["controls"].items():
                if value and key.partition(".")[0] in {
                    "identity",
                    "pitch",
                    "accents_en",
                    "accents_l1",
                    "mandarin",
                    "texture",
                    "room",
                }:
                    raise ValueError(f"{key} 修改声纹方向，只能用于 embedding 模式")
            if preset is not None:
                codes = _preset(runtime, preset, mode)
            elif has_voice:
                codes = voice.prompt_arrays.get("speaker_reference_codes")
                if codes is None:
                    codes = self.reference_codes(runtime, self.stored_audio(voice))
            if codes is None:
                raise ValueError("reference 模式需要参考录音、预设或 speaker_reference_codes")
            options["speaker_reference_codes"] = validate_codes(codes)
            return None, None, None

        if options["decode_context"]:
            raise ValueError("decode_context 只能用于 reference 模式")
        if preset is not None:
            vector = _preset(runtime, preset, mode)
        elif blend is not None:
            a, b = (_blend_source(runtime, item) for item in blend)
            vector = speaker_vectors(slerp(a, b, options["speaker_blend_t"]))
        else:
            vector, _, _ = super().voice_inputs(runtime, voice, mode, options)
        if vector is None and (options["speaker_cfg_scale"] != 1 or options["controls_cfg_scale"] != 1):
            raise ValueError("CFG 需要提供音色")
        return vector, None, None
