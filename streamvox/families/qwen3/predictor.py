"""封装 Qwen3 Code Predictor 深度码本预测阶段：自动拆头、2048 切片回退与原地嵌入累加。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ...backends.core_native import NativeCoreBridge, bind_native_core_for_model
from ...backends.llama.lora import GgufAdapterPool
from ...backends.llama.runtime import LlamaContextConfig, LlamaModel
from ...stages.base import MountedAdapter
from ...stages.depth_predictor import DepthLoopSpec, DepthPredictorStage, SplitHeadProjector
from ...stages.gpu_ops import GpuLinearOps
from ...stages.sampler import SamplingParams, UnifiedSampler
from .assets import CODEBOOK_VOCAB_SIZE, NUM_CODEBOOKS, PredictorSplitHeadAssets, Qwen3Assets


if TYPE_CHECKING:
    from ...backends.apple.qwen_indexed import IndexedDepth
    from ...backends.apple.qwen_lora import PredictorAdapters


def build_predictor_sampling_params(
    *,
    temperature: float = 0.9,
    top_p: float = 1.0,
    top_k: int = 50,
    do_sample: bool = True,
) -> SamplingParams:
    """构造 Qwen3 Code Predictor 单个子码本（2,048 候选）的采样配置。

    Args:
        temperature: 采样温度。
        top_p: Nucleus 截断概率。
        top_k: 仅保留前 k 个候选。
        do_sample: 为 False 时执行贪心 argmax。

    Returns:
        直接作用于 2,048 维单步子码本 logits 的 ``SamplingParams``。
    """
    return SamplingParams(
        do_sample=do_sample,
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
        min_p=0.0,
        repetition_penalty=1.0,
    )


class Qwen3CodePredictor:
    """Qwen3-TTS Code Predictor（Q1..Q15 深度码本预测器），基于 ``DepthPredictorStage``。

    核心优化：
    1. 上下文紧凑设为 ``n_ctx=64, n_batch=2, n_ubatch=2``，消除每帧 512 批缓冲分配；
    2. 命中 ``*_split_heads`` 离线拆头变体时通过 ``SplitHeadProjector`` 仅算 15×2,048 小头；
       存量 30,720 词表包自动走 ``logit_slice_size=2048`` 精确切片，零全词表掩码与排序；
    3. 原地向预分配 ``_summed_buf`` 累加 16 路码本嵌入，消除 16 次 ``.copy()`` 与临时列表开销。

    Args:
        model: 常驻 Predictor ``LlamaModel``（原版 30,720 词表或 ``*_split_heads`` 瘦身版）。
        assets: 已加载的 ``Qwen3Assets``。
        context_config: Predictor 上下文配置（推荐 ``n_ctx=64, n_batch=2, n_ubatch=2``）。
        adapter_pool: 可选 GGUF LoRA 句柄池。
        split_head_assets: 探测到的离线拆头权重；为空时走 2,048 切片回退路径。
        gpu_ops: 可选共享 ``GpuLinearOps`` 执行器。
        indexed: 使用离线无损索引预测器。运行时持有模型和适配器池。
        fused_predictor: 兼容旧版连续布局的 GGUF 预测器。
        native_core: 可选 ``streamvox_core`` 原生加速桥接器；命中时优先保留原始 Q8_0 拆头并走整帧紧循环。
    """

    def __init__(
        self,
        *,
        model: LlamaModel | IndexedDepth,
        assets: Qwen3Assets,
        context_config: LlamaContextConfig,
        adapter_pool: GgufAdapterPool | PredictorAdapters | None = None,
        split_head_assets: PredictorSplitHeadAssets | None = None,
        gpu_ops: GpuLinearOps | None = None,
        native_core: NativeCoreBridge | None = None,
        fused_predictor: Path | None = None,
        indexed: bool = False,
    ) -> None:
        self.assets = assets
        self._num_codebooks = assets.num_codebooks
        # 预分配单帧复用缓冲，避免高频 AR 热循环中每帧重复分配小数组。
        self._prefill_buf = np.empty((1, 2, assets.predictor_dim), dtype=np.float32)
        self._summed_buf = np.empty((assets.hidden_dim,), dtype=np.float32)
        self._codes_buf = np.empty((self._num_codebooks,), dtype=np.int64)

        self._apple = None
        if indexed:
            # IndexedDepth owns the predictor graph and all LoRA projections.
            # The runtime closes the model after detaching its adapters.
            self._apple = self.stage = model
            self.using_split_heads = False
            self.native_core = self._native_embed_tables = None
            return
        if fused_predictor is not None:
            from ...backends.apple.qwen_depth import QwenDepth

            self._apple = QwenDepth(fused_predictor)
        bound_core = bind_native_core_for_model(native_core, model)
        self.native_core: NativeCoreBridge | None = bound_core

        use_split_heads = split_head_assets is not None
        projector = self._build_split_head_projector(
            split_head_assets,
            gpu_ops=gpu_ops,
            native_core=bound_core,
        )
        loop_spec = DepthLoopSpec(
            num_codebooks=self._num_codebooks,
            prefill_tokens=2,
            token_offset_stride=0,
            logit_slice_size=None if use_split_heads else CODEBOOK_VOCAB_SIZE,
            use_external_split_heads=use_split_heads,
        )
        self.stage = DepthPredictorStage(
            stage_id="predictor",
            model=model,
            context_config=context_config,
            loop_spec=loop_spec,
            adapter_pool=adapter_pool,
            split_heads=projector,
            native_core=bound_core,
        )
        self.using_split_heads: bool = use_split_heads

        # 仅在启用原生整帧循环时构建连续 15 路 Predictor 查表矩阵，未启用时保持零额外内存占用。
        self._native_embed_tables: np.ndarray | None = (
            np.ascontiguousarray(
                np.stack(assets.emb_tables_1024[1 : self._num_codebooks], axis=0), dtype=np.float32
            )
            if self._apple is None and bound_core is not None and self._num_codebooks > 1
            else None
        )

    @staticmethod
    def _build_split_head_projector(
        split_head_assets: PredictorSplitHeadAssets | None,
        *,
        gpu_ops: GpuLinearOps | None,
        native_core: NativeCoreBridge | None,
    ) -> SplitHeadProjector | None:
        """按是否命中 ``streamvox_core`` 与原始 Q8_0 拆头选择最优投影器。"""
        if split_head_assets is None:
            return None
        # 启用原生核心时禁用 gpu_ops 托管，以保留原始 Q8_0 字节并允许整帧 C 紧循环连续打包。
        projector_gpu_ops = None if native_core is not None else gpu_ops
        if split_head_assets.q8_0_head_weights is not None:
            if split_head_assets.hidden_dim is None or split_head_assets.head_vocab_size is None:
                raise ValueError("Q8_0 拆头资产缺少 hidden_dim 或 head_vocab_size 元数据。")
            return SplitHeadProjector.from_q8_0(
                split_head_assets.q8_0_head_weights,
                hidden_dim=split_head_assets.hidden_dim,
                head_vocab_size=split_head_assets.head_vocab_size,
                gpu_ops=projector_gpu_ops,
                op_prefix="qwen3_pred_head",
                native_core=native_core,
            )
        return SplitHeadProjector(
            split_head_assets.head_weights,
            gpu_ops=projector_gpu_ops,
            op_prefix="qwen3_pred_head",
            native_core=native_core,
        )

    @property
    def adapter_fingerprint(self) -> str:
        """返回当前 Predictor 激活的 LoRA 组合指纹。"""
        return self.stage.adapter_fingerprint

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 Predictor 阶段的 GGUF LoRA 适配器组合，底座零重载。"""
        self.stage.mount_adapters(mounts)

    def unmount_adapters(self) -> None:
        """卸载 Predictor 全部动态 LoRA 适配器。"""
        self.stage.unmount_adapters()

    def reset_frame(self) -> None:
        """轻重置 Predictor 帧内 KV 缓存（纯 Attention 走 ``clear_data=False`` 零 memset）。"""
        self.stage.reset_frame()

    def predict_frame(
        self,
        master_hidden: np.ndarray,
        code_0: int,
        *,
        sampler: UnifiedSampler,
        sampling_params: SamplingParams,
    ) -> tuple[np.ndarray, np.ndarray]:
        """根据主干隐藏态与首码本 ``code_0`` 预测完整 16 路音频码本及累加嵌入。

        Args:
            master_hidden: Talker 当前步输出隐藏态 ``[hidden_dim]``。
            code_0: Talker 当前步采样的第 0 路码本编号。
            sampler: 请求独占的 ``UnifiedSampler`` 实例。
            sampling_params: 子码本采样配置。

        Returns:
            ``(frame_codes, summed_embed)`` 二元组：
            - ``frame_codes`` 为独立拷贝的 ``[16]`` ``int64`` 码本数组；
            - ``summed_embed`` 为原地复用缓冲中的 ``[hidden_dim]`` ``float32`` 16 路嵌入和
              （调用方应在下一次 ``predict_frame`` 前消费完毕）。
        """
        c0 = int(code_0)
        self._prefill_buf[0, 0] = self.assets.project_master_hidden(master_hidden)
        self._prefill_buf[0, 1] = self.assets.get_codec_embedding_1024(0, c0)

        self._codes_buf[0] = c0
        np.copyto(self._summed_buf, self.assets.get_codec_embedding(0, c0))
        if self._num_codebooks <= 1:
            return self._codes_buf.copy(), self._summed_buf

        # 每帧只读回一次完整码本。旧 F16 GGUF 附带 LoRA 时交给 llama.cpp。
        if self._apple is not None and (self._apple is self.stage or self.adapter_fingerprint == "base"):
            codes = self._apple.frame(self._prefill_buf, sampler, sampling_params)
            self._codes_buf[1:] = codes
            for i, token in enumerate(codes, start=1):
                self._summed_buf += self.assets.get_codec_embedding(i, int(token))
            return self._codes_buf.copy(), self._summed_buf

        # 命中可选 streamvox_core 时走单次整帧原生紧循环；0.6B 原地完成嵌入累加，1.7B 仅回收主干 2048 维累加。
        if self.stage.uses_native_core and self._native_embed_tables is not None:
            can_native_accum = not self.assets.has_projection
            sub_codes, accum, _steps = self.stage.decode_frame(
                self._prefill_buf,
                n_steps=self._num_codebooks - 1,
                sampler=sampler,
                sampling_params=sampling_params,
                seq_ids=(0,),
                step_input_mode="embed",
                embed_tables=self._native_embed_tables,
                base_accum_embed=self._summed_buf if can_native_accum else None,
                accumulate_embed=can_native_accum,
            )
            self._codes_buf[1:] = sub_codes
            if accum is not None:
                np.copyto(self._summed_buf, accum)
            else:
                for idx in range(self._num_codebooks - 1):
                    self._summed_buf += self.assets.get_codec_embedding(idx + 1, int(sub_codes[idx]))
            return self._codes_buf.copy(), self._summed_buf

        self.stage.reset_frame()
        logits, _hidden = self.stage.prefill_frame(
            self._prefill_buf,
            seq_ids=(0,),
            extract_output=True,
            step_index=0,
        )
        if logits is None:
            raise RuntimeError("Qwen3 Code Predictor prefill_frame 未返回有效 logits。")

        prev_code = sampler.sample(logits[0], sampling_params)
        self._codes_buf[1] = prev_code
        self._summed_buf += self.assets.get_codec_embedding(1, prev_code)

        # 阶梯推进 Q2..Q15：第 cs 步输入第 cs 路码本嵌入（位于 pos = cs + 1），产出第 cs+1 路码本。
        for cs in range(1, self._num_codebooks - 1):
            emb_1024 = self.assets.get_codec_embedding_1024(cs, prev_code)
            step_logits, _step_hidden = self.stage.step_embedding(
                emb_1024,
                position=cs + 1,
                seq_ids=(0,),
                step_index=cs,
            )
            prev_code = sampler.sample(step_logits[0], sampling_params)
            self._codes_buf[cs + 1] = prev_code
            self._summed_buf += self.assets.get_codec_embedding(cs + 1, prev_code)

        return self._codes_buf.copy(), self._summed_buf

    def close(self) -> None:
        """幂等释放 Predictor 适配器绑定与底层上下文。"""
        if self._apple is not None and self._apple is self.stage:
            self.stage.unmount_adapters()
            return
        if self._apple is not None:
            self._apple.close()
            self._apple = None
        self.stage.close()


__all__ = [
    "NUM_CODEBOOKS",
    "Qwen3CodePredictor",
    "build_predictor_sampling_params",
]
