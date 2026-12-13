"""构造 Qwen3-TTS 多模式 Prompt 嵌入，支持向量化 ICL 融合与前缀/后缀无损切分。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Sequence

import numpy as np

from .assets import Qwen3Assets
from .spec import SPECIAL_TOKENS


@dataclass(slots=True)
class Qwen3PromptData:
    """封装单次 Qwen3 Talker 推理所需的拆分式提示嵌入与流式尾文本池。

    设计意图：
    将初始 prompt 精确拆分为 ``prefix_embd``（跨目标文本可复用的静态/参考前缀）与
    ``suffix_embd``（至少含 1 个动态尾 token，用于产出首步 logits 与 ``master_hidden``），
    使 ``PrefixKVCache`` 在不牺牲 1 比特数学等价性的前提下复用 VRAM KV。

    Args:
        prefix_embd: 可复用前缀嵌入，形状为 ``[P, D]``（``float32`` 连续布局）。
        suffix_embd: 当前目标文本动态后缀嵌入，形状为 ``[S, D]``（``S >= 1``）。
        prefix_fingerprint: ``prefix_embd`` 的 64 位 SHA256 内容指纹。
        trailing_text_embd: 流式解码期间逐帧叠加的剩余文本嵌入 ``[T_trail, D]`` 或 None。
        spk_emb: 本次推理实际使用的说话人向量或 None。
        text: 当前分段待合成文本。
    """

    prefix_embd: np.ndarray
    suffix_embd: np.ndarray
    prefix_fingerprint: str
    trailing_text_embd: np.ndarray | None
    spk_emb: np.ndarray | None
    text: str

    @property
    def total_prompt_tokens(self) -> int:
        """返回完整初始提示的总 token 长度（``P + S``）。"""
        return int(self.prefix_embd.shape[0] + self.suffix_embd.shape[0])

    @property
    def full_embd(self) -> np.ndarray:
        """拼接返回完整二维初始提示矩阵 ``[P + S, D]``，供校验与诊断使用。"""
        if self.prefix_embd.shape[0] == 0:
            return self.suffix_embd
        return np.ascontiguousarray(np.vstack((self.prefix_embd, self.suffix_embd)), dtype=np.float32)


def _compute_array_fingerprint(array: np.ndarray) -> str:
    """对连续浮点矩阵的形状、类型与字节内容计算确定性 SHA256 指纹。"""
    contiguous = np.ascontiguousarray(array, dtype=np.float32)
    digest = hashlib.sha256()
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _longest_common_prefix_len(left: Sequence[int], right: Sequence[int]) -> int:
    """计算两个 token ID 序列的最长公共前缀长度，确保 BPE 边界粘连时不破坏等价性。"""
    limit = min(len(left), len(right))
    matched = 0
    while matched < limit and left[matched] == right[matched]:
        matched += 1
    return matched


class Qwen3PromptBuilder:
    """Qwen3-TTS 统一 Prompt 构造器（兼容 L1 克隆、ICL、非流式与纯 LoRA 合成）。

    Args:
        tokenizer: Qwen3 ``Tokenizer`` 实例（支持 ``.encode(text)``）。
        assets: 已加载的 ``Qwen3Assets`` 嵌入资产容器。
    """

    def __init__(self, tokenizer: Any, assets: Qwen3Assets) -> None:
        self.tokenizer = tokenizer
        self.assets = assets
        self._special = SPECIAL_TOKENS
        # 角色头在所有请求间完全恒定，初始化时一次性分词并缓存嵌入矩阵。
        self._role_embd: np.ndarray = self.assets.get_text_embeddings(self._encode_ids("<|im_start|>assistant\n"))
        self._codec_pad: np.ndarray = np.ascontiguousarray(
            self.assets.get_codec_embedding(0, self._special["PAD"]), dtype=np.float32
        )
        self._codec_bos: np.ndarray = np.ascontiguousarray(
            self.assets.get_codec_embedding(0, self._special["BOS"]), dtype=np.float32
        )
        self._tts_bos_plus_pad: np.ndarray = np.ascontiguousarray(
            self.assets.tts_bos + self._codec_pad, dtype=np.float32
        ).reshape(1, -1)

    def _encode_ids(self, text: str) -> list[int]:
        """将文本编码为整数 token ID 列表，兼容 ``tokenizers.Encoding`` 与列表返回。"""
        encoded = self.tokenizer.encode(text)
        ids = encoded.ids if hasattr(encoded, "ids") else encoded
        return [int(item) for item in ids]

    def _build_static_prefix(
        self,
        *,
        lang_id: int | None,
        spk_emb: np.ndarray | None,
        spk_id: int | None,
        instruct: str | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """构建跨目标文本恒定的基础前缀块 ``[P_static, D]`` 与实际生效的说话人向量。"""
        parts: list[np.ndarray] = []
        tts_pad = self.assets.tts_pad

        if instruct:
            ins_ids = self._encode_ids(f"<|im_start|>user\n{instruct}<|im_end|>\n")
            if ins_ids:
                parts.append(self.assets.get_text_embeddings(ins_ids))

        parts.append(self._role_embd)

        if lang_id is not None and 2048 <= int(lang_id) <= 2147:
            control_ids = [
                self._special["THINK"],
                self._special["THINK_BOS"],
                int(lang_id),
                self._special["THINK_EOS"],
            ]
        else:
            control_ids = [
                self._special["NOTHINK"],
                self._special["THINK_BOS"],
                self._special["THINK_EOS"],
            ]
        control_embd = np.ascontiguousarray(self.assets.emb_tables[0][control_ids], dtype=np.float32) + tts_pad
        parts.append(control_embd)

        active_spk: np.ndarray | None = None
        if spk_emb is not None:
            active_spk = np.ascontiguousarray(spk_emb, dtype=np.float32).reshape(-1)
            if active_spk.size != self.assets.hidden_dim:
                raise ValueError(
                    f"speaker_embedding 维度 {active_spk.size} 与模型 hidden_dim={self.assets.hidden_dim} 不一致。"
                )
            parts.append((tts_pad + active_spk).reshape(1, -1))
        elif spk_id is not None:
            active_spk = np.ascontiguousarray(self.assets.get_codec_embedding(0, int(spk_id)), dtype=np.float32)
            parts.append((tts_pad + active_spk).reshape(1, -1))

        parts.append(self._tts_bos_plus_pad)
        return np.ascontiguousarray(np.vstack(parts), dtype=np.float32), active_spk

    def _build_stream_body(
        self,
        *,
        text_ids: list[int],
        codes: np.ndarray | None,
        icl: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """构建流式模式（``stream=True``）的 body 与逐帧尾文本池。"""
        if not icl:
            first_text = np.asarray(self.assets.text_table[text_ids[0]], dtype=np.float32)
            body = np.ascontiguousarray((first_text + self._codec_bos).reshape(1, -1), dtype=np.float32)
            if len(text_ids) > 1:
                remaining = self.assets.get_text_embeddings(text_ids[1:])
                trailing = np.ascontiguousarray(
                    np.vstack((remaining, self.assets.tts_eos.reshape(1, -1))), dtype=np.float32
                )
            else:
                trailing = np.ascontiguousarray(self.assets.tts_eos.reshape(1, -1), dtype=np.float32)
            return body, trailing

        assert codes is not None
        text_pool_ids = text_ids + [self._special["TTS_EOS"]]
        text_embd = self.assets.get_text_embeddings(text_pool_ids)
        code_seq = self.assets.sum_codec_embeddings_seq(codes)
        code_embd = np.vstack((self._codec_bos.reshape(1, -1), code_seq))

        t_len = int(text_embd.shape[0])
        a_len = int(code_embd.shape[0])
        if t_len > a_len:
            body = np.ascontiguousarray(text_embd[:a_len] + code_embd, dtype=np.float32)
            trailing = np.ascontiguousarray(text_embd[a_len:], dtype=np.float32)
            return body, trailing

        if t_len < a_len:
            pad_seq = np.broadcast_to(self.assets.tts_pad, (a_len - t_len, self.assets.hidden_dim))
            text_padded = np.vstack((text_embd, pad_seq))
        else:
            text_padded = text_embd
        return np.ascontiguousarray(text_padded + code_embd, dtype=np.float32), None

    def _build_non_stream_body(
        self,
        *,
        text_ids: list[int],
        codes: np.ndarray | None,
        icl: bool,
    ) -> tuple[np.ndarray, None]:
        """构建非流式模式（``stream=False``）的完整 body。"""
        text_embd = np.vstack(
            (self.assets.get_text_embeddings(text_ids), self.assets.tts_eos.reshape(1, -1))
        )
        text_embd = np.ascontiguousarray(text_embd + self._codec_pad, dtype=np.float32)

        if not icl:
            bos_codec = (self.assets.tts_pad + self._codec_bos).reshape(1, -1)
            return np.ascontiguousarray(np.vstack((text_embd, bos_codec)), dtype=np.float32), None

        assert codes is not None
        code_seq = self.assets.sum_codec_embeddings_seq(codes)
        code_embd = np.vstack((self._codec_bos.reshape(1, -1), code_seq)) + self.assets.tts_pad
        return np.ascontiguousarray(np.vstack((text_embd, code_embd)), dtype=np.float32), None

    def build_prompt(
        self,
        *,
        text: str,
        lang_id: int | None = None,
        spk_emb: np.ndarray | None = None,
        spk_id: int | None = None,
        instruct: str | None = None,
        ref_text: str | None = None,
        codes: np.ndarray | None = None,
        icl: bool = False,
        stream: bool = True,
    ) -> Qwen3PromptData:
        """构建与官方 Qwen3-TTS 严格数学等价的拆分式 Prompt 数据。

        Args:
            text: 目标待合成文本片段。
            lang_id: 语言控制 token ID（2048..2147）或 None。
            spk_emb: 说话人声纹嵌入向量或 None。
            spk_id: 内置说话人编号（2800..3071）或 None。
            instruct: 可选指令文本。
            ref_text: 参考音频对应转写文本（仅 ``icl=True`` 时参与拼接）。
            codes: 参考音频码本矩阵 ``[T, 16]``（``icl=True`` 时必填）。
            icl: 是否启用上下文音频学习（In-Context Learning）克隆模式。
            stream: 是否采用流式文本步进模式。

        Returns:
            包含 ``prefix_embd``、``suffix_embd``、``prefix_fingerprint`` 与尾文本池的 ``Qwen3PromptData``。

        Raises:
            ValueError: ``icl=True`` 缺少参考 ``codes`` 或分词结果为空时抛出。
        """
        if icl and (codes is None or np.asarray(codes).size == 0):
            raise ValueError("启用 icl=True 时参考音频 prompt_codes 不能为空。")

        if icl and ref_text is not None:
            text_ids = self._encode_ids(ref_text + text)
            ref_ids = self._encode_ids(ref_text)
        else:
            text_ids = self._encode_ids(text)
            ref_ids = []

        if not text_ids:
            raise ValueError("输入文本分词结果为空，无法构建 Qwen3 Prompt。")

        static_prefix, active_spk = self._build_static_prefix(
            lang_id=lang_id,
            spk_emb=spk_emb,
            spk_id=spk_id,
            instruct=instruct,
        )
        if stream:
            body, trailing = self._build_stream_body(text_ids=text_ids, codes=codes, icl=icl)
        else:
            body, trailing = self._build_non_stream_body(text_ids=text_ids, codes=codes, icl=icl)

        # 在 icl=True 下将与参考文本严格重合的前导 body 并入可复用前缀，始终保留至少 1 token 在 suffix 以出首步输出。
        reusable_body_len = 0
        if icl and ref_ids:
            common_ref_len = _longest_common_prefix_len(ref_ids, text_ids)
            reusable_body_len = min(common_ref_len, max(0, int(body.shape[0]) - 1))

        if reusable_body_len > 0:
            prefix_embd = np.ascontiguousarray(np.vstack((static_prefix, body[:reusable_body_len])), dtype=np.float32)
            suffix_embd = np.ascontiguousarray(body[reusable_body_len:], dtype=np.float32)
        else:
            prefix_embd = static_prefix
            suffix_embd = body

        return Qwen3PromptData(
            prefix_embd=prefix_embd,
            suffix_embd=suffix_embd,
            prefix_fingerprint=_compute_array_fingerprint(prefix_embd),
            trailing_text_embd=trailing,
            spk_emb=active_spk,
            text=text,
        )


__all__ = [
    "Qwen3PromptBuilder",
    "Qwen3PromptData",
]
