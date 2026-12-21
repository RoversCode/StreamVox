"""封装 Qwen3 Talker 主干自回归阶段：M-RoPE 4D、KV 前缀缓存隔离与无重复惩罚采样。"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ...backends.llama.lora import GgufAdapterPool
from ...backends.llama.runtime import LlamaContextConfig, LlamaModel
from ...stages.autoregressive import AutoregressiveStage, PositionLayout
from ...stages.base import MountedAdapter
from ...stages.sampler import SamplingParams
from .assets import CODEBOOK_VOCAB_SIZE, Qwen3Assets
from .prompt_builder import Qwen3PromptData
from .spec import SPECIAL_TOKENS

if TYPE_CHECKING:
    from ...backends.apple.qwen_talker import IndexedTalker
    from ...backends.apple.qwen_lora import QwenAdapters


# Talker 词表允许采样的特殊控制码（常规音频码区间为 [0, 2048)）。
TALKER_ALLOWED_EXTRA_TOKENS: tuple[int, ...] = (
    SPECIAL_TOKENS["EOS"],
    SPECIAL_TOKENS["PAD"],
    SPECIAL_TOKENS["BOS"],
)


def build_talker_sampling_params(
    *,
    temperature: float = 0.9,
    top_p: float = 1.0,
    top_k: int = 50,
    min_p: float = 0.0,
    repeat_penalty: float = 1.05,
    do_sample: bool = True,
) -> SamplingParams:
    """构造 Qwen3 Talker 专用 ``SamplingParams``（严格白名单 ``[0, 2048) + {EOS, PAD, BOS}``）。

    Args:
        temperature: 采样温度。
        top_p: Nucleus 截断概率。
        top_k: 仅保留前 k 个候选。
        min_p: 最小相对概率下限。
        repeat_penalty: 重复惩罚系数。
        do_sample: 为 False 时退化为贪心 argmax。

    Returns:
        可直接传给 ``UnifiedSampler`` 的不可变 ``SamplingParams``。
    """
    return SamplingParams(
        do_sample=do_sample,
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
        min_p=float(min_p),
        repetition_penalty=float(repeat_penalty),
        allowed_range=(0, CODEBOOK_VOCAB_SIZE),
        allowed_extra_tokens=TALKER_ALLOWED_EXTRA_TOKENS,
    )


class TalkerPenaltyWindow:
    """O(1) 滑动窗口重复惩罚追踪器，彻底消除重复 ``accept()`` 与每步重扫历史。

    Args:
        window_size: 重复惩罚回溯窗口长度（``penalty_last_n``）；小于等于 0 时不记录。
    """

    def __init__(self, window_size: int) -> None:
        self._window_size = max(0, int(window_size))
        self._queue: deque[int] = deque()
        self._counts: dict[int, int] = {}
        self.history_set: set[int] = set()

    def record(self, token_id: int) -> None:
        """向滑动窗口追加一个新采样 token（每步仅调用一次）。"""
        if self._window_size <= 0:
            return
        tok = int(token_id)
        if len(self._queue) >= self._window_size:
            evicted = self._queue.popleft()
            remaining = self._counts.get(evicted, 1) - 1
            if remaining <= 0:
                self._counts.pop(evicted, None)
                self.history_set.discard(evicted)
            else:
                self._counts[evicted] = remaining
        self._queue.append(tok)
        self._counts[tok] = self._counts.get(tok, 0) + 1
        self.history_set.add(tok)


class Qwen3Talker:
    """Qwen3-TTS 主干自回归阶段封装，构建在 Layer 2 ``AutoregressiveStage`` 之上。

    核心能力：
    1. 采用 ``PositionLayout.MROPE_4D`` 原生 4D M-RoPE 位置布局；
    2. 通过 ``PrefixKVCache`` 在同音色跨句/多请求间复用参考前缀 KV，且键自动绑定
       ``adapter_fingerprint``，彻底阻断 LoRA 热切换时的跨音色 KV 污染；
    3. 复用单步融合缓冲，零额外拷贝完成 ``audio_embed + trailing_text_vec`` 注入。

    Args:
        model_id: 当前注册模型名（用于 ``PrefixCacheKey`` 隔离）。
        model: 常驻 Talker ``LlamaModel`` 实例。
        assets: 已加载的 ``Qwen3Assets``。
        context_config: Talker 上下文配置（须设 ``embeddings=True``）。
        adapter_pool: 可选 GGUF LoRA 句柄池。
        max_prefix_host_bytes: 主机温态 KV 前缀快照上限字节数。
    """

    def __init__(
        self,
        *,
        model_id: str,
        model: LlamaModel | IndexedTalker,
        assets: Qwen3Assets,
        context_config: LlamaContextConfig,
        adapter_pool: GgufAdapterPool | QwenAdapters | None = None,
        max_prefix_host_bytes: int = 256 * 1024 * 1024,
        indexed: bool = False,
    ) -> None:
        self.assets = assets
        self._n_ctx = int(context_config.n_ctx)
        self.stage = (
            model
            if indexed
            else AutoregressiveStage(
                stage_id="talker",
                model_id=model_id,
                model=model,
                context_config=context_config,
                position_layout=PositionLayout.MROPE_4D,
                adapter_pool=adapter_pool,
                max_prefix_host_bytes=max_prefix_host_bytes,
            )
        )
        self._fused_buf = np.empty((1, assets.hidden_dim), dtype=np.float32)
        self._trailing_text_pool: np.ndarray | None = None
        self._cur_pos: int = 0
        self._step_idx: int = 0

    @property
    def n_ctx(self) -> int:
        """返回当前 Talker 上下文容量。"""
        return self._n_ctx

    @property
    def current_position(self) -> int:
        """返回当前序列在 KV 缓存中的下一个写入绝对位置。"""
        return self._cur_pos

    @property
    def adapter_fingerprint(self) -> str:
        """返回当前 Talker 激活的 LoRA 组合指纹。"""
        return self.stage.adapter_fingerprint

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 Talker 阶段的 GGUF LoRA 适配器组合，底座模型零重载。"""
        self.stage.mount_adapters(mounts)

    def unmount_adapters(self) -> None:
        """卸载 Talker 全部动态 LoRA 适配器。"""
        self.stage.unmount_adapters()

    def prefill(self, prompt_data: Qwen3PromptData, *, seq_id: int = 0) -> tuple[np.ndarray, np.ndarray, bool]:
        """执行前缀缓存查找与后缀预填充，返回首步 logits、隐藏态与缓存命中标志。

        Args:
            prompt_data: 由 ``Qwen3PromptBuilder`` 构造的拆分式提示数据。
            seq_id: 工作序列编号，默认为 0。

        Returns:
            ``(logits_1d, master_hidden_1d, prefix_cache_hit)`` 三元组。

        Raises:
            ValueError: 提示总长度超出上下文容量上限时抛出。
            RuntimeError: 底层推理未能返回有效 logits 或隐藏态时抛出。
        """
        total_tokens = prompt_data.total_prompt_tokens
        if total_tokens >= self.n_ctx:
            raise ValueError(f"Qwen3 Talker 提示长度 {total_tokens} 超出上下文上限 n_ctx={self.n_ctx}。")

        cache_key = self.stage.make_prefix_cache_key(prompt_data.prefix_fingerprint)

        def _prefill_prefix(target_seq: int) -> int:
            prefix_len = int(prompt_data.prefix_embd.shape[0])
            if prefix_len == 0:
                return 0
            # 前缀本身不需要输出 logits/hidden，双关提取避免无意义的末位 lm_head 计算。
            self.stage.prefill_embeddings(
                (prompt_data.prefix_embd,),
                start_positions=(0,),
                seq_ids=(target_seq,),
                extract_logits=False,
                extract_embeddings=False,
            )
            return prefix_len

        prefix_len, cache_hit = self.stage.prefix_cache.prepare_for_request(
            cache_key,
            target_seq_ids=(seq_id,),
            prefill_fn=_prefill_prefix,
        )

        try:
            logits, hidden = self.stage.prefill_embeddings(
                (prompt_data.suffix_embd,),
                start_positions=(prefix_len,),
                seq_ids=(seq_id,),
                extract_logits=True,
                extract_embeddings=True,
            )
        except BaseException:
            self.finish_request(succeeded=False, seq_id=seq_id)
            raise

        if logits is None or hidden is None:
            self.finish_request(succeeded=False, seq_id=seq_id)
            raise RuntimeError("Qwen3 Talker prefill 未返回有效的 logits 与 master_hidden。")

        self._cur_pos = prefix_len + int(prompt_data.suffix_embd.shape[0])
        self._trailing_text_pool = prompt_data.trailing_text_embd
        self._step_idx = 0
        return logits[0], hidden[0], cache_hit

    def decode_step(self, audio_embed: np.ndarray, *, seq_id: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """推进 Talker 单步自回归解码：融合 16 路音频和嵌入与当前尾文本向量。

        Args:
            audio_embed: 当前帧 16 路码本叠加后的一维音频嵌入 ``[hidden_dim]``。
            seq_id: 工作序列编号，默认为 0。

        Returns:
            下一步的 ``(logits_1d, master_hidden_1d)`` 二元组。

        Raises:
            IndexError: 序列长度触达 ``n_ctx - 1`` 时抛出。
            RuntimeError: 底层推理未能返回有效 logits 或隐藏态时抛出。
        """
        if self._cur_pos >= self.n_ctx - 1:
            raise IndexError(f"Qwen3 Talker 上下文溢出：cur_pos={self._cur_pos} >= {self.n_ctx - 1}。")

        if self._trailing_text_pool is not None and self._step_idx < int(self._trailing_text_pool.shape[0]):
            text_vec = self._trailing_text_pool[self._step_idx]
        else:
            text_vec = self.assets.tts_pad

        np.add(audio_embed, text_vec, out=self._fused_buf[0])
        logits, hidden = self.stage.step_embeddings(
            self._fused_buf,
            positions=(self._cur_pos,),
            seq_ids=(seq_id,),
            extract_logits=True,
            extract_embeddings=True,
        )
        if logits is None or hidden is None:
            raise RuntimeError(f"Qwen3 Talker 在位置 {self._cur_pos} 未返回有效的 logits 与 master_hidden。")

        self._cur_pos += 1
        self._step_idx += 1
        return logits[0], hidden[0]

    def finish_request(self, *, succeeded: bool, seq_id: int = 0) -> None:
        """收尾当前 Talker 请求：成功时原地截断后缀保留热前缀，失败或取消时清空工作序列。"""
        self._trailing_text_pool = None
        self._cur_pos = 0
        self._step_idx = 0
        self.stage.prefix_cache.finish_request(succeeded=succeeded, target_seq_ids=(seq_id,))

    def reset_all(self) -> None:
        """彻底清空显存与主机前缀缓存及步进状态（用于初始化预热收尾）。"""
        self._trailing_text_pool = None
        self._cur_pos = 0
        self._step_idx = 0
        self.stage.prefix_cache.invalidate_all()

    def close(self) -> None:
        """幂等释放 Talker 前缀缓存、LoRA 绑定与底层上下文。"""
        self._trailing_text_pool = None
        self._cur_pos = 0
        self._step_idx = 0
        self.stage.close()


__all__ = [
    "Qwen3Talker",
    "TALKER_ALLOWED_EXTRA_TOKENS",
    "TalkerPenaltyWindow",
    "build_talker_sampling_params",
]
