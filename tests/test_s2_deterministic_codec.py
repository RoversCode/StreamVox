"""验证 S2-Pro 按 Stage 拆分确定性：Encoder 强制确定性，Decoder 按精度策略可配置。"""

from __future__ import annotations

import pytest

from streamvox.backends.device import PrecisionPolicy
from streamvox.families.s2_pro.vocoder import build_decoder_session_config, build_encoder_session_config


@pytest.mark.parametrize(
    "precision",
    [PrecisionPolicy.STRICT_FP32, PrecisionPolicy.LOSSLESS, PrecisionPolicy.NATIVE_BF16],
)
def test_codec_encoder_always_uses_deterministic_reductions(precision: PrecisionPolicy) -> None:
    """参考音频离散 VQ 编码器在任何精度档位下都必须保持确定性归约。"""
    config = build_encoder_session_config(backend="cuda", device_id=0, precision=precision)
    assert config.deterministic_compute is True
    assert config.use_tf32 is False


def test_codec_decoder_deterministic_compute_follows_precision_policy() -> None:
    """流式声码器仅在 STRICT_FP32 档启用确定性归约，LOSSLESS/NATIVE_BF16 释放最快卷积核。"""
    strict_cfg = build_decoder_session_config(backend="cuda", device_id=0, precision=PrecisionPolicy.STRICT_FP32)
    lossless_cfg = build_decoder_session_config(backend="cuda", device_id=0, precision=PrecisionPolicy.LOSSLESS)
    bf16_cfg = build_decoder_session_config(backend="cuda", device_id=0, precision=PrecisionPolicy.NATIVE_BF16)

    assert strict_cfg.deterministic_compute is True
    assert lossless_cfg.deterministic_compute is False
    assert bf16_cfg.deterministic_compute is False
