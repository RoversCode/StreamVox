"""参考音频波形规整、稳定内容哈希与统一重采样工具。"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from .voice_bundle import VoiceReference


def read_audio_file(path: Path) -> tuple[np.ndarray, int]:
    """优先直读音频。其他格式沿用 audioread 的小端 PCM16，输出采样点在前。"""
    import soundfile as sf

    try:
        return sf.read(str(path), dtype="float32", always_2d=False)
    except sf.SoundFileRuntimeError:
        import audioread

        with audioread.audio_open(str(path)) as reader:
            frames = np.frombuffer(b"".join(reader), dtype="<i2")
            audio = frames.astype(np.float32) / 32768.0
            if reader.channels > 1:
                audio = audio.reshape(-1, reader.channels)
            return audio, int(reader.samplerate)


def resample_channel(samples: np.ndarray, *, orig_sr: int, target_sr: int) -> np.ndarray:
    """用 librosa 同款 HQ 内核与补齐规则重采样单声道，避免导入整套分析依赖。"""
    import soxr

    if orig_sr == target_sr:
        return samples
    size = math.ceil(len(samples) * (target_sr / orig_sr))
    converted = soxr.resample(samples, orig_sr, target_sr, quality="soxr_hq")
    if len(converted) < size:
        return np.pad(converted, (0, size - len(converted)))
    return converted[:size]


def normalize_prompt_audio(audio: np.ndarray) -> np.ndarray:
    """将参考音频规整为一维连续内存布局的 float32 单声道波形。

    Args:
        audio: 输入波形数组，支持单声道或 `(channels, time)` / `(time, channels)` 多声道。

    Returns:
        返回连续的 1D `float32` 波形数组。
    """
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 2:
        # 音频库可能返回 (C, T) 或 (T, C)，按较小且不超过 8 的轴识别声道维并混合为单声道。
        if array.shape[0] <= 8 and array.shape[0] < array.shape[1]:
            array = np.mean(array, axis=0, dtype=np.float32)
        else:
            array = np.mean(array, axis=1, dtype=np.float32)
    elif array.ndim != 1:
        array = array.reshape(-1)
    return np.ascontiguousarray(array, dtype=np.float32)


def compute_prompt_audio_sha256(audio: np.ndarray, sample_rate: int) -> str:
    """结合目标采样率、形状与波形字节计算参考音频的稳定 SHA256。

    Args:
        audio: 已规整的单声道 `float32` 音频。
        sample_rate: 模型实际消费的目标采样率（Hz）。

    Returns:
        返回 64 位十六进制 SHA256 字符串。
    """
    normalized = np.ascontiguousarray(audio, dtype=np.float32)
    digest = hashlib.sha256()
    digest.update(str(int(sample_rate)).encode("ascii"))
    digest.update(str(normalized.dtype).encode("ascii"))
    digest.update(str(tuple(normalized.shape)).encode("ascii"))
    digest.update(normalized.tobytes(order="C"))
    return digest.hexdigest()


def build_voice_reference(
    *,
    audio: np.ndarray,
    sample_rate: int,
    index: int = 0,
    prompt_text: str | None = None,
) -> VoiceReference:
    """构造带内容哈希的标准化 `VoiceReference` 冷资产对象。

    Args:
        audio: 目标采样率下的参考波形。
        sample_rate: 目标采样率（Hz）。
        index: 多参考输入中的序号。
        prompt_text: 与该条参考音频对齐的参考转写文本。

    Returns:
        返回 `VoiceReference`。
    """
    normalized = normalize_prompt_audio(audio)
    return VoiceReference(
        audio=normalized,
        audio_sha256=compute_prompt_audio_sha256(normalized, sample_rate),
        index=int(index),
        prompt_text=prompt_text,
    )


def load_and_resample_audio(
    *,
    audio_path: str | Path | None = None,
    audio_data: np.ndarray | None = None,
    sample_rate: int | None = None,
    target_sample_rate: int,
) -> np.ndarray:
    """从文件路径或内存波形读取参考音频并重采样至目标采样率。

    Args:
        audio_path: 音频文件路径，与 `audio_data` 互斥。
        audio_data: 内存波形数组，与 `audio_path` 互斥。
        sample_rate: 传入 `audio_data` 时的原始采样率（Hz）。
        target_sample_rate: 模型要求的目标采样率（Hz）。

    Returns:
        返回目标采样率下的非空有限 1D `float32` 波形。

    Raises:
        ValueError: 来源冲突、缺失、采样率非法或波形为空/包含 NaN/Inf。
    """
    if (audio_path is None) == (audio_data is None):
        raise ValueError("audio_path 与 audio_data 必须且只能提供其一")
    if not isinstance(target_sample_rate, int) or isinstance(target_sample_rate, bool) or target_sample_rate <= 0:
        raise ValueError("target_sample_rate 必须是正整数")

    if audio_path is not None:
        resolved_path = Path(audio_path).expanduser().resolve()
        loaded, input_rate = read_audio_file(resolved_path)
        raw_audio = np.asarray(loaded, dtype=np.float32)
        orig_sr = int(input_rate)
    else:
        if sample_rate is None or not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError("提供 audio_data 时必须提供正整数 sample_rate")
        raw_audio = np.asarray(audio_data, dtype=np.float32)
        orig_sr = int(sample_rate)

    if raw_audio.size == 0 or not np.isfinite(raw_audio).all():
        raise ValueError("参考音频不能为空且必须仅包含有限浮点值")

    mono = normalize_prompt_audio(raw_audio)
    if orig_sr != target_sample_rate:
        mono = resample_channel(mono, orig_sr=orig_sr, target_sr=target_sample_rate)
        mono = normalize_prompt_audio(mono)

    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError("重采样后的参考音频为空或包含非有限值")
    return mono
