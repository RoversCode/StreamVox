"""VoxCPM2-GGUF 统一五层运行时：双 GGUF LM 原子前缀缓存、GPU FlowDiT、同进程 AudioVAE 双流流水线与混合 LoRA。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import threading
import time
from typing import Any, Iterator, Sequence

import numpy as np
import yaml

from ...assets.model_bundle import apple_components, validate_local_bundle
from ...assets.voice_bundle import MountedAdapter, VoiceProfile
from ...backends.cuda import CudaStream
from ...backends.device import (
    BackendStatus,
    ExecutionPlan,
    ExecutionTarget,
    PrecisionPolicy,
    build_execution_plan,
    resolve_cpu_thread_plan,
    select_llama_backend,
    select_onnx_backend,
)
from ...backends.llama.lora import AdapterKey, GgufAdapterPool
from ...backends.llama.native import GGML_TYPE_F16, GGML_TYPE_F32
from ...backends.llama.runtime import LlamaContextConfig, LlamaModel
from ...backends.ort.graph_runner import OrtGraphRunner, StatefulCudaGraphRunner
from ...backends.ort.lora import OrtLoraManager, OrtLoraMode
from ...backends.ort.session import OrtSessionConfig, OrtSessionFactory
from ...pipeline.chunking import ChunkPolicy
from ...pipeline.scheduler import CancellationToken, UnifiedStreamingPipeline
from ...pipeline.telemetry import StreamTelemetry
from ...stages.autoregressive import AutoregressiveStage
from ...stages.flow_dit import FlowDiTStage
from ...stages.gpu_ops import GpuLinearOps
from ...utils.log import logger
from ..base import RuntimeInfo
from ..text_processing import TextPreprocessConfig
from .assets import (
    LINEAR_ENC_TO_LM,
    LINEAR_FUSION_CONCAT,
    LINEAR_LM_TO_DIT,
    LINEAR_RES_TO_DIT,
    MMapEmbeddingTable,
    VoxCPM2AssetManifest,
    VoxCPM2LinearDims,
    apply_fsq,
    compute_voxcpm2_compat_fingerprint,
    load_voxcpm2_asset_manifest,
    predict_stop_logits,
    register_voxcpm2_linear_ops,
)
from .input_builder import HybridInputBuilder, HybridPreparedInputs
from .spec import (
    VOXCPM2_GGUF_SPEC,
    VOXCPM2_TEXT_PREPROCESS_CONFIG,
    VoxCPM2GGUFModelSpec,
    preprocess_voxcpm2_text,
)
from .tokenizer_tools import CharTokenizerWrapper, load_voxcpm2_tokenizer
from .vocoder import AudioVAEStreamingVocoder


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "voxcpm2_gguf.yaml"
SUPPORTED_ADAPTER_STAGES: tuple[str, ...] = ("base_lm", "residual_lm", "locdit")
_LOCDIT_CORE_INPUTS: frozenset[str] = frozenset({"x", "mu", "t", "cond", "dt"})
_ORT_TYPE_TO_DTYPE: dict[str, np.dtype] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(int32)": np.dtype(np.int32),
}


@dataclass(slots=True)
class VoxCPM2GGUFConfig:
    """描述 VoxCPM2-GGUF 运行时的默认超参、上下文容量与缓存预算。

    Args:
        n_ctx: 双 GGUF LM 默认上下文长度。
        default_mode: 有参考音频但未显式传 ``mode`` 时的默认模式编号（1=``ref``）。
        max_length: 文本分段单段上限，同时决定停止头异常保护上限 ``max_length * 2``。
        min_length: 过短文本段合并下限。
        inference_timesteps: LocDiT 扩散步数（默认 10 步，CFG-Zero-Star 实际运行 9 步）。
        cfg_value: Classifier-Free Guidance 缩放系数。
        streaming_prefix_len: 流式上下文 patch 窗口长度。
        base_n_gpu_layers: ``base_lm`` 卸载至 GPU 的层数（-1 表示全部卸载）。
        residual_n_gpu_layers: ``residual_lm`` 卸载至 GPU 的层数（-1 表示全部卸载）。
        max_prefix_host_bytes: 双 LM ``PrefixKVCache`` 各自的主机温态 LRU 上限字节数。
    """

    n_ctx: int = 8192
    default_mode: int = 1
    max_length: int = 300
    min_length: int = 20
    inference_timesteps: int = 10
    cfg_value: float = 2.0
    streaming_prefix_len: int = 4
    base_n_gpu_layers: int = -1
    residual_n_gpu_layers: int = -1
    max_prefix_host_bytes: int = 512 * 1024 * 1024


def load_voxcpm2_config(config_path: Path | None = None) -> VoxCPM2GGUFConfig:
    """从 YAML 配置文件加载 VoxCPM2-GGUF 默认运行时参数。

    Args:
        config_path: 可选配置文件路径，缺省读取 ``streamvox/families/config/voxcpm2_gguf.yaml``。

    Returns:
        解析完成的 ``VoxCPM2GGUFConfig`` 实例。
    """
    target = CONFIG_PATH if config_path is None else Path(config_path)
    if not target.is_file():
        return VoxCPM2GGUFConfig()
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    runtime_cfg = payload.get("runtime", {})
    return VoxCPM2GGUFConfig(
        n_ctx=int(runtime_cfg.get("default_n_ctx", runtime_cfg.get("n_ctx", 8192))),
        default_mode=int(runtime_cfg.get("default_mode", 1)),
        max_length=int(runtime_cfg.get("max_length", 300)),
        min_length=int(runtime_cfg.get("min_length", 20)),
        inference_timesteps=int(runtime_cfg.get("inference_timesteps", 10)),
        cfg_value=float(runtime_cfg.get("cfg_value", 2.0)),
        streaming_prefix_len=int(runtime_cfg.get("streaming_prefix_len", 4)),
        base_n_gpu_layers=int(runtime_cfg.get("base_n_gpu_layers", -1)),
        residual_n_gpu_layers=int(runtime_cfg.get("residual_n_gpu_layers", -1)),
        max_prefix_host_bytes=int(runtime_cfg.get("max_prefix_host_bytes", 512 * 1024 * 1024)),
    )


@dataclass(slots=True)
class _DecodeState:
    """单段潜变量自回归循环的当前隐藏状态与前驱 patch 快照。"""

    lm_hidden: np.ndarray
    residual_hidden: np.ndarray
    prefix_patch: np.ndarray
    position: int


class _HybridOrtLoraManager:
    """在同一 ``FlowDiTStage`` 中同时支持 ``onnx_fixed_slot`` 与 ``onnx_adapter`` 的管理器。"""

    def __init__(self, *, max_bytes: int = 256 * 1024 * 1024) -> None:
        self._ort_adapter = OrtLoraManager(mode=OrtLoraMode.ORT_ADAPTER, max_bytes=max_bytes)
        self._fixed_slot = OrtLoraManager(mode=OrtLoraMode.FIXED_SLOT, max_bytes=max_bytes)

    def load_ort_adapter(self, key: AdapterKey, adapter_path: Path) -> Any:
        """委托加载 ``ort.LoraAdapter`` 到模式 2A 池。"""
        return self._ort_adapter.load_ort_adapter(key, adapter_path)

    def build_run_options(self, active_keys: Sequence[AdapterKey], base_options: Any | None = None) -> Any:
        """委托构造绑定 ``ort.LoraAdapter`` 的 ``RunOptions``。"""
        return self._ort_adapter.build_run_options(active_keys, base_options=base_options)

    def apply_fixed_slots(self, runner: Any, slot_tensors: dict[str, np.ndarray] | None, scale: float) -> None:
        """委托按最大秩零填充并原地覆写 Fixed-Slot 槽位。"""
        self._fixed_slot.apply_fixed_slots(runner, slot_tensors, scale)

    def evict(self, key: AdapterKey) -> bool:
        """从模式 2A 池中精确剔除单个 ``ort.LoraAdapter`` 并归还字节预算。

        Layer 1 ``OrtLoraManager`` 暂未提供公开单键驱逐接口（Wave 3 收口补齐后替换为公开调用），
        此处在其内部锁保护下剔除条目，确保与 LRU 计数一致。

        Args:
            key: 待驱逐的适配器缓存键。

        Returns:
            命中并剔除返回 True，否则返回 False。
        """
        inner = self._ort_adapter
        with inner._lock:
            entry = inner._adapters.pop(key, None)
            if entry is None:
                return False
            inner._total_bytes -= int(entry[1])
            return True

    def clear(self) -> None:
        """释放两种模式的全部适配器缓存。"""
        self._ort_adapter.clear()
        self._fixed_slot.clear()


class _CpuFixedSlotRunner:
    """在 CPU/DirectML 后端下承载 Fixed-Slot LocDiT ONNX 图的轻量适配器。"""

    def __init__(self, runner: OrtGraphRunner, fixed_slot_specs: dict[str, tuple[tuple[int, ...], np.dtype]]) -> None:
        self._runner = runner
        self._fixed_slot_specs = dict(fixed_slot_specs)
        self._slot_values: dict[str, np.ndarray] = {
            name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in self._fixed_slot_specs.items()
        }
        self.output_names = runner.output_names
        self.providers = runner.providers

    @property
    def fixed_slot_specs(self) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
        """返回只读 Fixed-Slot 槽位规格映射。"""
        return dict(self._fixed_slot_specs)

    def update_fixed_slot_buffers(self, host_or_device_tensors: dict[str, np.ndarray | int]) -> None:
        """更新主机侧 Fixed-Slot 权重张量。"""
        for name, value in host_or_device_tensors.items():
            if not isinstance(value, np.ndarray):
                raise TypeError("CPU/DML Fixed-Slot 仅支持 np.ndarray。")
            self._slot_values[name] = np.ascontiguousarray(value)

    def step(self, feeds: dict[str, np.ndarray], *, copy_outputs_to_host: Sequence[str] = ()) -> dict[str, Any]:
        """合并 Fixed-Slot 权重输入并执行单步前向。"""
        _ = copy_outputs_to_host
        merged = dict(feeds)
        merged.update(self._slot_values)
        return self._runner.run(merged)

    def close(self) -> None:
        """释放底层 ``OrtGraphRunner`` 与槽位缓存。"""
        self._slot_values.clear()
        self._runner.close()


def _inspect_fixed_slot_specs(
    model_path: Path,
    session_config: OrtSessionConfig,
) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    """探测 Fixed-Slot LocDiT ONNX 图中除核心 5 输入外的全部静态槽位规格。"""
    probe_cfg = replace(session_config, backend="cpu", enable_cuda_graph=False, cuda_stream_ptr=None)
    probe_sess = OrtSessionFactory.create(model_path, probe_cfg)
    specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    for meta in probe_sess.get_inputs():  # type: ignore[attr-defined]
        if meta.name in _LOCDIT_CORE_INPUTS:
            continue
        shape = tuple(int(dim) if isinstance(dim, int) and dim > 0 else 1 for dim in meta.shape)
        dtype = _ORT_TYPE_TO_DTYPE.get(str(meta.type), np.dtype(np.float32))
        specs[str(meta.name)] = (shape, dtype)
    del probe_sess
    return specs


def _resolve_execution_plan(device: str, execution_plan: ExecutionPlan | None) -> ExecutionPlan:
    """将可选外部执行计划或设备字符串归一化为包含 ``llama`` 与 ``onnx`` 目标的 ``ExecutionPlan``。"""
    if execution_plan is not None:
        return execution_plan
    return build_execution_plan(device, families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)


def _extract_target(plan: ExecutionPlan, family: str) -> ExecutionTarget:
    """从执行计划提取指定后端家族目标；缺失时按 ``raw_device`` 补齐。"""
    existing = plan.get(family)
    if existing is not None:
        return existing
    fallback = build_execution_plan(plan.raw_device, families=(family,), precision=plan.precision)  # type: ignore[arg-type]
    target = fallback.get(family)
    assert target is not None
    return target


class VoxCPM2GGUFRuntime:
    """VoxCPM2-GGUF 统一五层运行时（实现 ``ModelRuntime`` 协议）。

    核心特性：
    1. 双 GGUF LM（``base_lm`` + ``residual_lm``）接入统一 ``backends/llama`` 与原子双 LM ``PrefixKVCache``；
    2. 84MB 轻量投影与 FSQ/StopPredictor 迁入 ``GpuLinearOps`` 预转置连续矩阵；
    3. ``LocDiT`` 接入 ``FlowDiTStage`` + CUDA Graph（固定 GPU ``OrtValue``，``mu/cond/dt`` 每 patch 仅 H2D 一次）；
    4. ``LocDiT`` 与 ``LocEnc`` 在 ``cuda + NATIVE_BF16`` 下自动启用 ``*.cuda_bf16.onnx``，CPU/DML 严格保留 FP32；
    5. ``AudioVAE`` 废弃 ``spawn`` 子进程与 ``self.results`` 泄漏，改用 ``UnifiedStreamingPipeline`` + 独立 ``CudaStream`` 双图 Ping-Pong；
    6. 支持 ``base_lm`` + ``residual_lm`` GGUF LoRA 与 ``locdit`` ONNX LoRA（Fixed-Slot / ``ort.LoraAdapter``）混合挂载。

    Args:
        model_dir: 本地模型 bundle 根目录。
        model_spec: 模型规格，默认 ``VOXCPM2_GGUF_SPEC``。
        device: 设备意图（仅在未传 ``execution_plan`` 时生效）。
        n_ctx: 可选上下文容量覆盖。
        verify_model_sha256: 初始化时是否核验运行资产 SHA256。
        fast_verify: 是否启用快速校验票据。
        execution_plan: 引擎构建的统一执行计划（含后端偏好与 ``PrecisionPolicy``）。
        text_preprocess_config: 可选文本预处理配置覆盖。
    """

    _apple_worker = None

    def __init__(
        self,
        *,
        model_dir: Path,
        model_spec: VoxCPM2GGUFModelSpec | None = None,
        device: str = "auto",
        n_ctx: int | None = None,
        verify_model_sha256: bool = True,
        fast_verify: bool = False,
        execution_plan: ExecutionPlan | None = None,
        text_preprocess_config: TextPreprocessConfig | None = None,
    ) -> None:
        init_started = time.perf_counter()
        self.model_spec = model_spec or VOXCPM2_GGUF_SPEC
        self.model_name = self.model_spec.model_name
        self.bundle_root = Path(model_dir).resolve()
        self.execution_plan = _resolve_execution_plan(device, execution_plan)
        self.precision = self.execution_plan.precision
        self.text_preprocess_config = text_preprocess_config or VOXCPM2_TEXT_PREPROCESS_CONFIG
        self.config = load_voxcpm2_config()
        if n_ctx is not None:
            self.config.n_ctx = int(n_ctx)
        elif self.precision is PrecisionPolicy.APPLE_MIXED:
            # 双 LM 按实际输入自动扩容。短对话无需常驻两份 8192 位置的 KV。
            self.config.n_ctx = min(1024, self.config.n_ctx)

        # 提前声明全部资源字段，确保半初始化异常也能由 shutdown() 安全逆序回收。
        self._closed = False
        self._init_warmed = False
        self._request_lock = threading.Lock()
        # 串行化 create_voice 编码与流式 AR 线程对同一组 CUDA Graph 会话及锁页缓冲的访问。
        self._onnx_compute_lock = threading.RLock()
        self._active_cancel_token: CancellationToken | None = None
        self._active_adapter_ids: tuple[str, ...] = ()
        self._known_adapter_keys: dict[str, set[AdapterKey]] = {}
        self.last_prepared_summary: dict[str, int | str] = {}

        self._compute_stream: CudaStream | None = None
        self._vocoder_stream: CudaStream | None = None
        self.gpu_ops: GpuLinearOps | None = None
        self.embedding_table: MMapEmbeddingTable | None = None
        self.text_tokenizer: CharTokenizerWrapper | None = None
        self.audio_encoder_runner: OrtGraphRunner | None = None
        self.locenc_runner: Any | None = None
        self.locdit_base_runner: Any | None = None
        self._ort_lora_manager: _HybridOrtLoraManager | None = None
        self.flow_dit: FlowDiTStage | None = None
        self.base_model: LlamaModel | None = None
        self.residual_model: LlamaModel | None = None
        self.base_adapter_pool: GgufAdapterPool | None = None
        self.residual_adapter_pool: GgufAdapterPool | None = None
        self.base_stage: AutoregressiveStage | None = None
        self.residual_stage: AutoregressiveStage | None = None
        self.input_builder: HybridInputBuilder | None = None
        self.vocoder: AudioVAEStreamingVocoder | None = None
        self.pipeline: UnifiedStreamingPipeline | None = None
        self._dit_hidden_buf: np.ndarray | None = None
        self._dit_cond_buf: np.ndarray | None = None
        self._linear_dims: VoxCPM2LinearDims | None = None
        self.locenc_selected_path: Path | None = None
        self.locdit_selected_path: Path | None = None

        try:
            self._init_components(
                verify_model_sha256=verify_model_sha256,
                fast_verify=fast_verify,
                init_started=init_started,
            )
        except BaseException:
            self.shutdown()
            raise

    @property
    def sample_rate(self) -> int:
        """返回 VoxCPM2 声码器输出采样率（48000 Hz）。"""
        return int(self.assets.audio_output_sample_rate)

    def _init_components(
        self,
        *,
        verify_model_sha256: bool,
        fast_verify: bool,
        init_started: float,
    ) -> None:
        """按设备规划校验资产并初始化五层组件、静态后端快照与运行时信息。"""
        llama_res = select_llama_backend(
            target=_extract_target(self.execution_plan, "llama"),
            model_label=self.model_name,
        )
        onnx_res = select_onnx_backend(
            target=_extract_target(self.execution_plan, "onnx"),
            model_label=self.model_name,
        )
        self.gguf_backend = llama_res.backend
        self.gguf_device_id = 0 if llama_res.gpu_index is None else int(llama_res.gpu_index)
        self.onnx_backend = onnx_res.backend
        self.onnx_device_id = 0 if onnx_res.device_index is None else int(onnx_res.device_index)

        bundle_result = validate_local_bundle(
            self.bundle_root,
            self.model_name,
            verify_model_sha256=verify_model_sha256,
            fast_verify=fast_verify,
        )
        self.ckpt_root = self.bundle_root / "ckpt"
        self.assets: VoxCPM2AssetManifest = load_voxcpm2_asset_manifest(
            self.ckpt_root,
            native=apple_components(
                bundle_result, self.ckpt_root, "vox_encoder", "vox_decoder", "vox_locenc", "vox_locdit",
                enabled=self.precision is PrecisionPolicy.APPLE_MIXED,
            ),
            declared_files=tuple(bundle_result.asset_paths),
            bundle_variants=bundle_result.variants,
        )

        # 1. 初始化词嵌入表、分词器与 84MB 预转置轻量线性算子。
        self.embedding_table = MMapEmbeddingTable(self.assets.embedding_metadata)
        self.text_tokenizer = load_voxcpm2_tokenizer(self.assets.tokenizer_path)
        ops_backend = "cuda" if self.onnx_backend == "cuda" else ("dml" if self.onnx_backend == "dml" else "cpu")
        self.gpu_ops = GpuLinearOps(backend=ops_backend, device_id=self.onnx_device_id, use_tf32=False)
        self._linear_dims = register_voxcpm2_linear_ops(self.assets, self.gpu_ops)

        mu_dim = self._linear_dims.lm_to_dit_out + self._linear_dims.res_to_dit_out
        self._dit_hidden_buf = np.empty((1, mu_dim), dtype=np.float32)
        self._dit_cond_buf = np.empty((1, self.assets.latent_dim, self.assets.patch_size), dtype=np.float32)

        # 2. 初始化 CUDA 双非阻塞流（Stream 0 归 AR/LocDiT/LocEnc，Stream 1 归 Vocoder 线程独占）。
        if self.onnx_backend == "cuda":
            self._compute_stream = CudaStream(device_id=self.onnx_device_id)
            self._vocoder_stream = CudaStream(device_id=self.onnx_device_id)

        # 3. 按 PrecisionPolicy 与后端严格门禁挑选 ONNX 变体（仅 CUDA + NATIVE_BF16 启用 BF16）。
        self.locenc_selected_path = OrtSessionFactory.select_variant_path(
            self.assets.locenc_onnx_path,
            backend=self.onnx_backend,
            precision=self.precision,
            variant_map=self.assets.locenc_variants,
        )
        self.locdit_selected_path = OrtSessionFactory.select_variant_path(
            self.assets.locdit_onnx_path,
            backend=self.onnx_backend,
            precision=self.precision,
            variant_map=self.assets.locdit_variants,
        )

        onnx_thread_plan = resolve_cpu_thread_plan(is_gpu=self.onnx_backend != "cpu")
        ort_threads = onnx_thread_plan.n_threads if self.onnx_backend == "cpu" else 1
        base_ort_cfg = OrtSessionConfig(
            backend=self.onnx_backend,
            device_id=self.onnx_device_id,
            intra_op_threads=ort_threads,
            inter_op_threads=1,
            use_tf32=False,
        )

        self._init_onnx_stages(base_ort_cfg=base_ort_cfg, mu_dim=mu_dim)
        self._init_llama_stages()

        self.input_builder = HybridInputBuilder(
            audio_encoder_runner=self.audio_encoder_runner,
            locenc_runner=self.locenc_runner,
            tokenizer=self.text_tokenizer,
            audio_start_token=self.assets.audio_start_token,
            ref_audio_start_token=self.assets.ref_audio_start_token,
            ref_audio_end_token=self.assets.ref_audio_end_token,
            patch_size=self.assets.patch_size,
            latent_dim=self.assets.latent_dim,
            chunk_size=self.assets.chunk_size,
            sample_rate=self.assets.audio_encode_sample_rate,
            compute_lock=self._onnx_compute_lock,
        )

        # 4. 构造 O(1) 静态后端事实快照，完整覆盖进程内全部 4 个 ONNX 会话（零反射）。
        assert self.audio_encoder_runner is not None
        assert self.locenc_runner is not None
        assert self.locdit_base_runner is not None
        assert self.vocoder is not None
        assert self.base_model is not None and self.residual_model is not None

        sessions = {}
        if self._apple_worker is None:
            sessions["audio_encoder"] = tuple(self.audio_encoder_runner.providers)
            sessions["audio_vae_decoder"] = tuple(self.vocoder.providers)
            sessions["locenc"] = tuple(self.locenc_runner.providers)
            sessions["locdit"] = tuple(self.locdit_base_runner.providers)
        self.backend_status = BackendStatus(
            llama_backend=self.gguf_backend,
            llama_device_id=None if self.gguf_backend == "cpu" else self.gguf_device_id,
            onnx_backend=self.onnx_backend if self._apple_worker is None else None,
            onnx_device_id=None if self.onnx_backend == "cpu" else self.onnx_device_id,
            onnx_sessions=sessions,
            mlx_stages=(
                ("audio_encoder", "locenc", "locdit", "audio_vae_decoder")
                if self._apple_worker is not None else ()
            ),
        )

        compat_fp = compute_voxcpm2_compat_fingerprint(
            self.assets,
            base_n_layer=self.base_model.n_layer,
            base_n_embd=self.base_model.n_embd,
            residual_n_layer=self.residual_model.n_layer,
            residual_n_embd=self.residual_model.n_embd,
            manifest_compat_fingerprint=bundle_result.compat_fingerprint,
        )
        self.runtime_info = RuntimeInfo(
            model=self.model_name,
            family=self.model_spec.family_name,
            bundle_loaded=True,
            asset_count=len(bundle_result.asset_paths),
            compat_fingerprint=compat_fp,
            metadata={
                "bundle_root": str(self.bundle_root),
                "precision": self.precision.value,
                "mlx_stages": ",".join(self.backend_status.mlx_stages),
                "gguf_backend": str(self.gguf_backend),
                "onnx_backend": self.backend_status.onnx_backend or "mlx",
                "locdit_asset": self.locdit_selected_path.name,
                "locenc_asset": self.locenc_selected_path.name,
                "init_seconds": f"{time.perf_counter() - init_started:.3f}",
            },
        )

    def _init_onnx_stages(self, *, base_ort_cfg: OrtSessionConfig, mu_dim: int) -> None:
        """初始化 AudioEncoder、LocEnc、FlowDiTStage 与同进程 AudioVAE 流水线。"""
        assert self.locenc_selected_path is not None and self.locdit_selected_path is not None
        assert self._linear_dims is not None

        apple_decoder = None
        if self.precision is PrecisionPolicy.APPLE_MIXED:
            from ...backends.apple.inference_thread import InferenceThread
            from ...backends.apple.voxcpm import DiffusionEstimator, LocalEncoder
            from ...backends.apple.voxcpm_vae import AudioDecoder, AudioEncoder

            self._apple_worker = worker = InferenceThread("voxcpm2")
            self.audio_encoder_runner = worker.call(AudioEncoder, self.assets.audio_encoder_onnx_path, worker)
            self.locenc_runner = worker.call(LocalEncoder, self.locenc_selected_path, worker)
            self.locdit_base_runner = worker.call(DiffusionEstimator, self.locdit_selected_path, worker)
            apple_decoder = worker.call(AudioDecoder, self.assets.audio_decoder_stateful_onnx_path)
        else:
            self.audio_encoder_runner = OrtGraphRunner(
                self.assets.audio_encoder_onnx_path, base_ort_cfg, stream=self._compute_stream,
            )

        if self.onnx_backend == "cuda":
            assert self._compute_stream is not None
            # VoxCPM2 的 LocEnc/LocDiT 含少量 CPU 形状辅助节点，开启 CUDA Graph 时保留 CPU EP 分区，
            # 主 provider 不回退仍由 OrtSessionFactory.verify_session_provider() 严格兜底。
            cuda_graph_cfg = replace(base_ort_cfg, disable_cpu_fallback=False)
            self.locenc_runner = StatefulCudaGraphRunner(
                self.locenc_selected_path,
                cuda_graph_cfg,
                stream=self._compute_stream,
                input_specs={"patches": ((1, 1, self.assets.patch_size, self.assets.latent_dim), np.float32)},
                output_specs={"locenc_hidden": ((1, 1, self._linear_dims.enc_to_lm_in), np.float32)},
            )
            self.locdit_base_runner = StatefulCudaGraphRunner(
                self.locdit_selected_path,
                cuda_graph_cfg,
                stream=self._compute_stream,
                input_specs={
                    "x": ((2, self.assets.latent_dim, self.assets.patch_size), np.float32),
                    "mu": ((2, mu_dim), np.float32),
                    "t": ((2,), np.float32),
                    "cond": ((2, self.assets.latent_dim, self.assets.patch_size), np.float32),
                    "dt": ((2,), np.float32),
                },
                output_specs={"velocity": ((2, self.assets.latent_dim, self.assets.patch_size), np.float32)},
                # 同一 patch 的 9 步 Euler 中 mu/cond/dt 恒定，仅在首步执行 H2D。
                constant_input_names=("mu", "cond", "dt"),
            )
        elif self._apple_worker is None:
            self.locenc_runner = OrtGraphRunner(self.locenc_selected_path, base_ort_cfg)
            self.locdit_base_runner = OrtGraphRunner(self.locdit_selected_path, base_ort_cfg)

        self._ort_lora_manager = _HybridOrtLoraManager()

        def _build_fixed_slot_runner(fixed_path: Path) -> Any:
            slot_specs = _inspect_fixed_slot_specs(fixed_path, base_ort_cfg)
            if self.onnx_backend == "cuda":
                assert self._compute_stream is not None
                cuda_graph_cfg = replace(base_ort_cfg, disable_cpu_fallback=False)
                runner = StatefulCudaGraphRunner(
                    fixed_path,
                    cuda_graph_cfg,
                    stream=self._compute_stream,
                    input_specs={
                        "x": ((2, self.assets.latent_dim, self.assets.patch_size), np.float32),
                        "mu": ((2, mu_dim), np.float32),
                        "t": ((2,), np.float32),
                        "cond": ((2, self.assets.latent_dim, self.assets.patch_size), np.float32),
                        "dt": ((2,), np.float32),
                    },
                    output_specs={"velocity": ((2, self.assets.latent_dim, self.assets.patch_size), np.float32)},
                    fixed_slot_lora_specs=slot_specs,
                    constant_input_names=("mu", "cond", "dt"),
                )
                runner.warmup()
                return runner
            return _CpuFixedSlotRunner(OrtGraphRunner(fixed_path, base_ort_cfg), slot_specs)

        self.flow_dit = FlowDiTStage(
            stage_id="locdit",
            estimator_path=self.locdit_selected_path,
            session_config=base_ort_cfg,
            stream=self._compute_stream,
            lora_manager=self._ort_lora_manager,  # type: ignore[arg-type]
            fixed_slot_estimator_path=self.assets.locdit_fixed_slot_onnx_path,
            base_runner=self.locdit_base_runner,
            base_solver=self.locdit_base_runner.solve_euler if self._apple_worker is not None else None,
            fixed_slot_runner_factory=_build_fixed_slot_runner,
        )

        self.vocoder = AudioVAEStreamingVocoder(
            decoder_onnx_path=self.assets.audio_decoder_stateful_onnx_path,
            runner=apple_decoder,
            metadata_path=self.assets.audio_vae_export_metadata_path,
            session_config=base_ort_cfg,
            patch_size=self.assets.patch_size,
            decode_chunk_size=self.assets.decode_chunk_size,
            latent_dim=self.assets.latent_dim,
            sample_rate=self.assets.audio_output_sample_rate,
            stream=self._vocoder_stream,
        )
        self.pipeline = UnifiedStreamingPipeline(
            self.vocoder,
            max_inflight_chunks=1 if self._apple_worker is not None else 2,
            thread_name_prefix="voxcpm2-vocoder",
            frame_executor=self._apple_worker.executor if self._apple_worker is not None else None,
        )

    def _init_llama_stages(self) -> None:
        """初始化双 GGUF LM（base_lm 与 residual_lm）、适配器池与自回归阶段。"""
        gguf_is_gpu = self.gguf_backend != "cpu"
        thread_plan = resolve_cpu_thread_plan(is_gpu=gguf_is_gpu)
        kv_type = GGML_TYPE_F32 if self.precision == PrecisionPolicy.STRICT_FP32 else GGML_TYPE_F16
        n_ctx = int(self.config.n_ctx)
        n_batch = min(n_ctx, 2048)
        n_ubatch = min(n_batch, 128 if self._apple_worker is not None else 512)

        self.base_model = LlamaModel(
            self.assets.base_lm_gguf_path,
            backend=self.gguf_backend,
            device_id=self.gguf_device_id,
            n_gpu_layers=self.config.base_n_gpu_layers if gguf_is_gpu else 0,
        )
        self.residual_model = LlamaModel(
            self.assets.residual_lm_gguf_path,
            backend=self.gguf_backend,
            device_id=self.gguf_device_id,
            n_gpu_layers=self.config.residual_n_gpu_layers if gguf_is_gpu else 0,
        )
        self.base_adapter_pool = GgufAdapterPool(self.base_model)
        self.residual_adapter_pool = GgufAdapterPool(self.residual_model)

        ctx_cfg = LlamaContextConfig(
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_ubatch=n_ubatch,
            n_seq_max=1,
            embeddings=True,
            flash_attn=True,
            kv_type=kv_type,
            offload_kqv=gguf_is_gpu,
            op_offload=gguf_is_gpu,
            kv_unified=True,
            n_threads=thread_plan.n_threads,
            n_threads_batch=thread_plan.n_threads_batch,
        )
        self.base_stage = AutoregressiveStage(
            stage_id="base_lm",
            model_id=self.model_name,
            model=self.base_model,
            context_config=ctx_cfg,
            adapter_pool=self.base_adapter_pool,
            max_prefix_host_bytes=int(self.config.max_prefix_host_bytes),
        )
        self.residual_stage = AutoregressiveStage(
            stage_id="residual_lm",
            model_id=self.model_name,
            model=self.residual_model,
            context_config=ctx_cfg,
            adapter_pool=self.residual_adapter_pool,
            max_prefix_host_bytes=int(self.config.max_prefix_host_bytes),
        )

    def warmup_for_init(self) -> None:
        """在引擎初始化完成前预热双 GGUF LM、LocEnc、LocDiT 与声码器 CUDA Graph。"""
        if self._closed:
            raise RuntimeError("VoxCPM2GGUFRuntime 已经关闭，无法预热。")
        if self._init_warmed:
            return
        assert self.input_builder is not None
        assert self.base_stage is not None and self.residual_stage is not None
        assert self.flow_dit is not None and self.pipeline is not None
        assert self._linear_dims is not None

        logger.info("[voxcpm2] 开始预热双 GGUF 语言模型、LocEnc、LocDiT 和 AudioVAE")
        try:
            # 1. 预热 AudioVAE encoder 与 LocEnc（同时捕获单 patch CUDA Graph）。
            warmup_wave = np.zeros((self.assets.patch_size * self.assets.chunk_size,), dtype=np.float32)
            warmup_feat = self.input_builder.encode_audio(warmup_wave, padding_mode="left")
            if hasattr(self.locenc_runner, "warmup"):
                self.locenc_runner.warmup()
            self.input_builder.encode_audio_feat(warmup_feat)

            # 2. 预热 LocDiT 底座图与单 patch 扩散路径。
            if hasattr(self.locdit_base_runner, "warmup"):
                self.locdit_base_runner.warmup()
            self._decode_single_patch(
                lm_hidden=np.zeros((self._linear_dims.lm_to_dit_in,), dtype=np.float32),
                residual_hidden=np.zeros((self._linear_dims.res_to_dit_in,), dtype=np.float32),
                prefix_patch=np.zeros((self.assets.patch_size, self.assets.latent_dim), dtype=np.float32),
                inference_timesteps=int(self.config.inference_timesteps),
                cfg_value=float(self.config.cfg_value),
                rng=np.random.default_rng(0),
            )

            # 3. 在唯一持久 Vocoder 线程预热 AudioVAE 并捕获双图 Ping-Pong CUDA Graph。
            self.pipeline.warmup_vocoder()

            # 4. 预热双 GGUF LM 上下文并立刻轻重置，防止脏状态流入首次请求。
            base_zero = np.zeros((1, self.base_model.n_embd_inp), dtype=np.float32)  # type: ignore[union-attr]
            res_zero = np.zeros((1, self.residual_model.n_embd_inp), dtype=np.float32)  # type: ignore[union-attr]
            try:
                self.base_stage.prefill_embeddings(
                    [base_zero], start_positions=[0], seq_ids=[0], extract_logits=False, extract_embeddings=True
                )
                self.residual_stage.prefill_embeddings(
                    [res_zero], start_positions=[0], seq_ids=[0], extract_logits=False, extract_embeddings=True
                )
            finally:
                self.base_stage.context.clear_memory()
                self.residual_stage.context.clear_memory()

            self._init_warmed = True
            logger.info("[voxcpm2] 初始化预热完成")
        except BaseException:
            self.shutdown()
            raise

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 ``base_lm``、``residual_lm`` 与 ``locdit`` 的混合 LoRA 适配器组合，底座零重载。

        Args:
            mounts: 当前请求需要激活的跨阶段适配器列表；空序列卸载全部 LoRA。
        """
        if self._closed:
            raise RuntimeError("VoxCPM2GGUFRuntime 已经关闭。")
        self._validate_adapter_stages(mounts)
        # 流式生成期间热切 LoRA 会污染在途请求并与 llama_decode 竞态，必须拒绝。
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("VoxCPM2GGUFRuntime 当前已有活动合成请求，禁止在流式生成期间热切 LoRA。")
        try:
            self._mount_adapters_locked(mounts)
        finally:
            self._request_lock.release()

    def _mount_adapters_locked(self, mounts: Sequence[MountedAdapter]) -> None:
        """在已持有 ``_request_lock`` 的前提下将混合 LoRA 组合应用到三个阶段。"""
        self._validate_adapter_stages(mounts)
        assert self.base_stage is not None and self.residual_stage is not None and self.flow_dit is not None

        for mount in mounts:
            self._record_known_adapter(mount)

        self.base_stage.mount_adapters(mounts)
        self.residual_stage.mount_adapters(mounts)
        self.flow_dit.mount_adapters(mounts)
        self._active_adapter_ids = tuple(
            mount.adapter_id for mount in mounts if round(float(mount.scale), 4) != 0.0
        )

    def preload_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """提前将指定音色的 GGUF 与 ONNX 适配器加载进各自 LRU 池，消除首次热切抖动。

        Args:
            mounts: 待预装的适配器挂载列表。
        """
        if self._closed:
            raise RuntimeError("VoxCPM2GGUFRuntime 已经关闭。")
        self._validate_adapter_stages(mounts)

        for mount in mounts:
            self._record_known_adapter(mount)
            key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
            if mount.stage_id == "base_lm" and mount.format == "gguf_lora" and self.base_adapter_pool is not None:
                self.base_adapter_pool.get_or_load(key, mount.path)
                continue
            if mount.stage_id == "residual_lm" and mount.format == "gguf_lora" and self.residual_adapter_pool is not None:
                self.residual_adapter_pool.get_or_load(key, mount.path)
                continue
            if mount.stage_id == "locdit" and mount.format == "onnx_adapter" and self._ort_lora_manager is not None:
                self._ort_lora_manager.load_ort_adapter(key, mount.path)

    def evict_adapter(self, voice_id: str) -> None:
        """从运行时适配器池安全驱逐指定音色关联的缓存句柄。

        若目标音色当前仍处于激活状态，会先从上下文卸载全部适配器后再释放原生句柄，
        杜绝悬垂 ``llama_adapter_lora*`` 指针。

        Args:
            voice_id: 音色唯一标识或适配器 ID。
        """
        if self._closed:
            return
        # 非阻塞获取：若在消费音频生成器的同一线程调用，阻塞等待会直接死锁。
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("VoxCPM2GGUFRuntime 当前已有活动合成请求，禁止在流式生成期间驱逐 LoRA。")
        try:
            matched_keys = self._collect_matching_adapter_keys(voice_id)
            if not matched_keys:
                return
            if any(aid == voice_id or aid.startswith(f"{voice_id}:") for aid in self._active_adapter_ids):
                self._mount_adapters_locked(())
            for key in matched_keys:
                self._evict_single_key(key)
        finally:
            self._request_lock.release()

    def _evict_single_key(self, key: AdapterKey) -> None:
        """按阶段将单个适配器键从对应的 GGUF 或 ONNX 适配器池中驱逐。"""
        if key.stage_id == "base_lm" and self.base_adapter_pool is not None:
            self.base_adapter_pool.evict(key)
            return
        if key.stage_id == "residual_lm" and self.residual_adapter_pool is not None:
            self.residual_adapter_pool.evict(key)
            return
        if key.stage_id == "locdit" and self._ort_lora_manager is not None:
            self._ort_lora_manager.evict(key)

    def synthesize_stream(
        self,
        *,
        text: str,
        voice: VoiceProfile,
        mode: str,
        control_text: str | None = None,
        prompt_text: str | None = None,
        min_length: int | None = None,
        max_length: int | None = None,
        remove_meaningless_chars: bool = True,
        seed: int | None = None,
        inference_timesteps: int | None = None,
        cfg_value: float | None = None,
        telemetry: StreamTelemetry | None = None,
        adapters: Sequence[MountedAdapter] = (),
    ) -> Iterator[np.ndarray]:
        """按双流异步流水线逐块产出 48kHz 单声道 ``float32`` PCM 音频。

        本方法在取得请求互斥锁之后才挂载 ``adapters``，确保被拒绝的并发请求绝不会改写
        在途请求的 LoRA 组合，也不会在 ``llama_decode`` 期间从其他线程调用 ``llama_set_adapters_lora``。

        Args:
            text: 待合成的完整文本。
            voice: 当前音色对象（含可选 L1 预编码提示数组与元数据）。
            mode: 已归一化并校验的模式（``text``/``ref``/``continuation``/``ref_continuation``）。
            control_text: 可选控制文本（仅 ``text/ref`` 有效）。
            prompt_text: 可选覆盖的续写参考文本。
            min_length: 过短文本分段合并下限。
            max_length: 单段文本上限（同时用于推导异常保护 patch 上限）。
            remove_meaningless_chars: 是否过滤非白名单字符。
            seed: 可选随机种子；传入后按段偏移确定性复现。
            inference_timesteps: 可选扩散步数覆盖。
            cfg_value: 可选 CFG 引导系数覆盖。
            telemetry: 可选结构化埋点对象，结束时自动回填聚合指标。
            adapters: 本次请求需激活的跨阶段 LoRA 组合（空序列表示纯底座）。

        Yields:
            非空的连续一维 ``float32`` PCM 音频块数组。
        """
        if self._closed:
            raise RuntimeError("VoxCPM2GGUFRuntime 已经关闭。")
        if not isinstance(text, str) or not text:
            raise ValueError("voxcpm2-gguf synthesize requires non-empty text")
        assert self.text_tokenizer is not None and self.input_builder is not None and self.pipeline is not None

        resolved_max_len = int(max_length) if max_length is not None else int(self.config.max_length)
        resolved_min_len = int(min_length) if min_length is not None else int(self.config.min_length)
        processed = preprocess_voxcpm2_text(
            text=text,
            tokenizer=self.text_tokenizer,
            language="auto",
            max_length=resolved_max_len,
            min_length=resolved_min_len,
            config=self.text_preprocess_config,
            remove_meaningless_chars=remove_meaningless_chars,
        )
        segments = processed.segments
        if not segments:
            raise ValueError("voxcpm2-gguf text preprocessing produced no segments")

        max_patches = max(1, resolved_max_len * 2)
        timesteps = int(inference_timesteps) if inference_timesteps is not None else int(self.config.inference_timesteps)
        resolved_cfg = float(cfg_value) if cfg_value is not None else float(self.config.cfg_value)
        request_adapters = tuple(adapters)
        self._validate_adapter_stages(request_adapters)

        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("VoxCPM2GGUFRuntime 当前已有活动合成请求，禁止并发重入。")

        request_started = time.perf_counter()
        total_prefill_ms = 0.0
        total_ar_ms = 0.0
        total_vocoder_ms = 0.0
        total_audio_seconds = 0.0
        total_frames = 0
        total_chunks = 0
        first_chunk_ms = 0.0
        first_chunk_recorded = False
        any_prefix_hit = False

        try:
            # 持锁后再挂载 LoRA 并构造提示缓存，严防跨请求音色污染。
            self._mount_adapters_locked(request_adapters)
            prompt_cache = self._build_segment_prompt_cache(voice=voice, mode=mode, prompt_text=prompt_text)
            for seg_idx, segment in enumerate(segments):
                if self._closed:
                    break
                logger.info("[voxcpm2-gguf] 正在推理第 %d 段文本：%s", seg_idx, segment)
                prepared = self.input_builder.build_standard_inputs(
                    target_text=segment,
                    prompt_cache=prompt_cache,
                    control_text=control_text,
                    streaming_prefix_len=int(self.config.streaming_prefix_len),
                )
                self.last_prepared_summary = {
                    "mode": str(prepared.mode),
                    "text_length": int(prepared.text_length),
                    "context_len": int(prepared.context_len),
                    "input_length": int(prepared.text_token.shape[0]),
                    "ref_prefix_len": int(prepared.ref_prefix_len),
                    "max_generation_patches": int(max_patches),
                }
                seg_seed = None if seed is None else int(seed) + seg_idx
                seg_telemetry = StreamTelemetry()
                seg_metrics = {"prefill_ms": 0.0, "prefix_hit": False}

                def _producer(cancel_token: CancellationToken) -> Iterator[np.ndarray]:
                    self._active_cancel_token = cancel_token
                    yield from self._generate_segment_patches(
                        prepared=prepared,
                        max_generation_patches=max_patches,
                        inference_timesteps=timesteps,
                        cfg_value=resolved_cfg,
                        rng=np.random.default_rng(seg_seed),
                        cancel_token=cancel_token,
                        metrics_out=seg_metrics,
                    )

                stream_iter = self.pipeline.run_stream(
                    frame_producer=_producer,
                    chunk_policy=ChunkPolicy(steady_frames=1, first_chunk_frames=1),
                    telemetry=seg_telemetry,
                    stream_started_at=request_started if not first_chunk_recorded else None,
                )
                try:
                    for audio_chunk in stream_iter:
                        if not first_chunk_recorded:
                            first_chunk_recorded = True
                            first_chunk_ms = (time.perf_counter() - request_started) * 1000.0
                            # 让起播端在收到首包时就能从耗时中扣除一次性的提示预填充。
                            if telemetry is not None:
                                telemetry.first_chunk_ms = first_chunk_ms
                                telemetry.prefill_ms = total_prefill_ms + float(seg_metrics["prefill_ms"])
                        yield audio_chunk
                finally:
                    stream_iter.close()
                    self._active_cancel_token = None
                    total_prefill_ms += float(seg_metrics["prefill_ms"])
                    total_ar_ms += float(seg_telemetry.ar_ms)
                    total_vocoder_ms += float(seg_telemetry.vocoder_ms)
                    total_audio_seconds += float(seg_telemetry.audio_seconds)
                    total_frames += int(seg_telemetry.frames_generated)
                    total_chunks += int(seg_telemetry.chunks_emitted)
                    any_prefix_hit = any_prefix_hit or bool(seg_metrics["prefix_hit"])
        finally:
            if telemetry is not None:
                telemetry.prefill_ms = total_prefill_ms
                telemetry.first_chunk_ms = first_chunk_ms
                telemetry.total_ms = (time.perf_counter() - request_started) * 1000.0
                telemetry.audio_seconds = total_audio_seconds
                telemetry.frames_generated = total_frames
                telemetry.chunks_emitted = total_chunks
                telemetry.ar_ms = total_ar_ms
                telemetry.vocoder_ms = total_vocoder_ms
                telemetry.prefix_cache_hit = any_prefix_hit
                telemetry.active_adapters = self._active_adapter_ids
            self._request_lock.release()

    def _build_segment_prompt_cache(
        self,
        *,
        voice: VoiceProfile,
        mode: str,
        prompt_text: str | None,
    ) -> Any:
        """按最终模式从 ``VoiceProfile.prompt_arrays`` 裁剪构造 ``HybridPromptCache``。"""
        if mode == "text":
            return None
        assert self.input_builder is not None
        arrays = voice.prompt_arrays
        use_continuation = mode in {"continuation", "ref_continuation"}
        use_reference = mode in {"ref", "ref_continuation"}
        resolved_prompt_text: str | None = None
        if use_continuation:
            resolved_prompt_text = prompt_text if prompt_text not in (None, "") else voice.prompt_meta.get("prompt_text")
        return self.input_builder.build_prompt_cache(
            prompt_text=resolved_prompt_text,
            prompt_audio_feat=arrays.get("prompt_audio_feat") if use_continuation else None,
            prompt_locenc_hidden=arrays.get("prompt_locenc_hidden") if use_continuation else None,
            reference_audio_feat=arrays.get("reference_audio_feat") if use_reference else None,
            reference_locenc_hidden=arrays.get("reference_locenc_hidden") if use_reference else None,
        )

    def _generate_segment_patches(
        self,
        *,
        prepared: HybridPreparedInputs,
        max_generation_patches: int,
        inference_timesteps: int,
        cfg_value: float,
        rng: np.random.Generator,
        cancel_token: CancellationToken,
        metrics_out: dict[str, Any],
    ) -> Iterator[np.ndarray]:
        """执行单段原子前缀/后缀 Prefill 与潜变量 patch 步进循环。"""
        assert self.base_stage is not None and self.residual_stage is not None and self.gpu_ops is not None

        used_prefix_cache = False
        stopped = False
        try:
            prefill_t0 = time.perf_counter()
            state, prefix_hit, used_prefix_cache = self._prefill_prepared(
                prepared,
                max_generation_patches=max_generation_patches,
            )
            metrics_out["prefill_ms"] = (time.perf_counter() - prefill_t0) * 1000.0
            metrics_out["prefix_hit"] = prefix_hit

            for _step_idx in range(int(max_generation_patches)):
                if cancel_token.is_cancelled:
                    return
                curr_patch, stop_logits = self._decode_single_patch(
                    lm_hidden=state.lm_hidden,
                    residual_hidden=state.residual_hidden,
                    prefix_patch=state.prefix_patch,
                    inference_timesteps=inference_timesteps,
                    cfg_value=cfg_value,
                    rng=rng,
                )
                state.prefix_patch = curr_patch
                yield curr_patch

                if cancel_token.is_cancelled:
                    return
                if int(np.argmax(stop_logits, axis=-1)) == 1:
                    stopped = True
                    return

                curr_embed = self._encode_patch_for_next_step(curr_patch)
                _, base_out = self.base_stage.step_embeddings(
                    curr_embed,
                    positions=(state.position,),
                    seq_ids=(0,),
                    extract_logits=False,
                    extract_embeddings=True,
                )
                assert base_out is not None
                lm_hidden = apply_fsq(self.gpu_ops, self.assets.fsq_layer.scale, base_out[0]).reshape(-1)
                concat_in = np.concatenate([lm_hidden, curr_embed], axis=-1).astype(np.float32, copy=False)
                residual_in = self.gpu_ops.linear(LINEAR_FUSION_CONCAT, concat_in)
                _, res_out = self.residual_stage.step_embeddings(
                    residual_in,
                    positions=(state.position,),
                    seq_ids=(0,),
                    extract_logits=False,
                    extract_embeddings=True,
                )
                assert res_out is not None
                state.lm_hidden = np.ascontiguousarray(lm_hidden, dtype=np.float32)
                state.residual_hidden = np.ascontiguousarray(res_out[0], dtype=np.float32)
                state.position += 1

            if not stopped and not cancel_token.is_cancelled:
                raise RuntimeError(
                    f"voxcpm2-gguf generation exceeded max_generation_patches={max_generation_patches} "
                    "before stop predictor fired"
                )
        finally:
            if used_prefix_cache:
                succeeded = bool(stopped and not cancel_token.is_cancelled)
                self.base_stage.prefix_cache.finish_request(succeeded=succeeded, target_seq_ids=(0,))
                self.residual_stage.prefix_cache.finish_request(succeeded=succeeded, target_seq_ids=(0,))

    def _prefill_prepared(
        self,
        prepared: HybridPreparedInputs,
        *,
        max_generation_patches: int,
    ) -> tuple[_DecodeState, bool, bool]:
        """执行双 LM 原子参考前缀缓存复用的 Prefill，返回初始解码状态与缓存命中标志。"""
        assert self.base_stage is not None and self.residual_stage is not None
        assert self.embedding_table is not None and self.gpu_ops is not None

        total_len = int(prepared.text_token.shape[0])
        required_ctx = total_len + int(max_generation_patches) + 16
        self.base_stage.reserve_ctx(required_ctx)
        self.residual_stage.reserve_ctx(required_ctx)

        locenc_hidden = self._resolve_prepared_locenc(prepared)
        prefix_len = int(prepared.ref_prefix_len)
        can_use_prefix_cache = (
            prefix_len > 0
            and prefix_len < total_len
            and prepared.ref_prefix_fingerprint is not None
        )

        if can_use_prefix_cache:
            return self._prefill_with_atomic_prefix_cache(
                prepared=prepared,
                locenc_hidden=locenc_hidden,
                prefix_len=prefix_len,
            )

        # 非参考前缀模式：先尝试把显存中的旧参考前缀备份到主机温态缓存，再轻重置工作序列。
        self._stash_and_clear_stage(self.base_stage)
        self._stash_and_clear_stage(self.residual_stage)
        state = self._prefill_slice(
            prepared=prepared,
            locenc_hidden=locenc_hidden,
            start=0,
            stop=total_len,
        )
        return state, False, False

    def _prefill_with_atomic_prefix_cache(
        self,
        *,
        prepared: HybridPreparedInputs,
        locenc_hidden: np.ndarray,
        prefix_len: int,
    ) -> tuple[_DecodeState, bool, bool]:
        """通过双 LM 组合适配器指纹键原子复用 ``[ref_start, ref_audio, ref_end]`` 前缀 KV。"""
        assert self.base_stage is not None and self.residual_stage is not None
        assert prepared.ref_prefix_fingerprint is not None

        # residual_lm 的前缀输入依赖 base_lm 的隐状态，因此原子键必须同时纳入双 LM 的适配器指纹。
        dual_adapter_fp = f"{self.base_stage.adapter_fingerprint}|{self.residual_stage.adapter_fingerprint}"
        atomic_prompt_fp = hashlib.sha256(
            f"{prepared.ref_prefix_fingerprint}|{dual_adapter_fp}".encode("ascii")
        ).hexdigest()
        base_key = self.base_stage.make_prefix_cache_key(atomic_prompt_fp)
        res_key = self.residual_stage.make_prefix_cache_key(atomic_prompt_fp)

        prefix_cache_box: dict[str, np.ndarray] = {}

        def _compute_prefix_embeds() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            text_emb, feat_emb, text_mask, feat_mask = self._build_slice_embeddings(
                prepared=prepared,
                locenc_hidden=locenc_hidden,
                start=0,
                stop=prefix_len,
            )
            combined = np.ascontiguousarray(text_mask * text_emb + feat_mask * feat_emb, dtype=np.float32)
            prefix_cache_box["feat_emb"] = feat_emb
            prefix_cache_box["text_mask"] = text_mask
            prefix_cache_box["feat_mask"] = feat_mask
            return combined, feat_emb, text_mask, feat_mask

        def _prefill_base_prefix(seq_id: int) -> int:
            combined, _feat_emb, _t_mask, _f_mask = _compute_prefix_embeds()
            positions = np.arange(0, prefix_len, dtype=np.int32)
            seq_ids = np.full(prefix_len, int(seq_id), dtype=np.int32)
            _, base_raw = self.base_stage.context.decode_embeddings(  # type: ignore[union-attr]
                combined,
                positions,
                seq_ids,
                logits_indices=tuple(range(prefix_len)),
                extract_logits=False,
                extract_embeddings=True,
            )
            assert base_raw is not None
            prefix_cache_box["base_raw"] = base_raw
            return prefix_len

        def _prefill_residual_prefix(seq_id: int) -> int:
            # 若仅 base_lm 命中而 residual_lm 未命中，先重算 base 前缀以保证两者严格同源。
            if "base_raw" not in prefix_cache_box:
                self.base_stage.context.seq_rm(0, -1, -1)  # type: ignore[union-attr]
                _prefill_base_prefix(0)
            base_raw = prefix_cache_box["base_raw"]
            feat_emb = prefix_cache_box["feat_emb"]
            text_mask = prefix_cache_box["text_mask"]
            feat_mask = prefix_cache_box["feat_mask"]
            assert self.gpu_ops is not None
            base_timeline = apply_fsq(self.gpu_ops, self.assets.fsq_layer.scale, base_raw) * feat_mask + base_raw * text_mask
            res_in = self.gpu_ops.linear(
                LINEAR_FUSION_CONCAT,
                np.concatenate([base_timeline, feat_mask * feat_emb], axis=-1),
            )
            self.residual_stage.prefill_embeddings(  # type: ignore[union-attr]
                [res_in],
                start_positions=[0],
                seq_ids=[seq_id],
                extract_logits=False,
                extract_embeddings=False,
            )
            return prefix_len

        _, base_hit = self.base_stage.prefix_cache.prepare_for_request(
            base_key,
            target_seq_ids=(0,),
            prefill_fn=_prefill_base_prefix,
        )
        try:
            _, res_hit = self.residual_stage.prefix_cache.prepare_for_request(
                res_key,
                target_seq_ids=(0,),
                prefill_fn=_prefill_residual_prefix,
            )
        except BaseException:
            self.base_stage.prefix_cache.finish_request(succeeded=False, target_seq_ids=(0,))
            raise

        total_len = int(prepared.text_token.shape[0])
        try:
            state = self._prefill_slice(
                prepared=prepared,
                locenc_hidden=locenc_hidden,
                start=prefix_len,
                stop=total_len,
            )
        except BaseException:
            # 后缀预填充失败（如 KV 已满）时必须收尾双 LM 前缀状态，否则后续请求将永久卡在 _in_request。
            self.base_stage.prefix_cache.finish_request(succeeded=False, target_seq_ids=(0,))
            self.residual_stage.prefix_cache.finish_request(succeeded=False, target_seq_ids=(0,))
            raise
        return state, bool(base_hit and res_hit), True

    def _prefill_slice(
        self,
        *,
        prepared: HybridPreparedInputs,
        locenc_hidden: np.ndarray,
        start: int,
        stop: int,
    ) -> _DecodeState:
        """在双 LM 当前 KV 之上增量预填充半开区间 ``[start, stop)`` 并返回末位隐藏态。"""
        assert self.base_stage is not None and self.residual_stage is not None and self.gpu_ops is not None

        length = stop - start
        text_emb, feat_emb, text_mask, feat_mask = self._build_slice_embeddings(
            prepared=prepared,
            locenc_hidden=locenc_hidden,
            start=start,
            stop=stop,
        )
        combined = np.ascontiguousarray(text_mask * text_emb + feat_mask * feat_emb, dtype=np.float32)
        positions = np.arange(start, stop, dtype=np.int32)
        seq_ids = np.zeros(length, dtype=np.int32)

        # residual_lm 预填充依赖区间内全部位置的 base 隐藏态，因此显式请求全区间 logits_indices。
        _, base_raw = self.base_stage.context.decode_embeddings(
            combined,
            positions,
            seq_ids,
            logits_indices=tuple(range(length)),
            extract_logits=False,
            extract_embeddings=True,
        )
        assert base_raw is not None
        base_timeline = apply_fsq(self.gpu_ops, self.assets.fsq_layer.scale, base_raw) * feat_mask + base_raw * text_mask
        residual_inputs = self.gpu_ops.linear(
            LINEAR_FUSION_CONCAT,
            np.concatenate([base_timeline, feat_mask * feat_emb], axis=-1),
        )
        _, residual_hidden = self.residual_stage.prefill_embeddings(
            [residual_inputs],
            start_positions=[start],
            seq_ids=[0],
            extract_logits=False,
            extract_embeddings=True,
        )
        assert residual_hidden is not None
        return _DecodeState(
            lm_hidden=np.ascontiguousarray(base_timeline[-1], dtype=np.float32),
            residual_hidden=np.ascontiguousarray(residual_hidden[0], dtype=np.float32),
            prefix_patch=np.ascontiguousarray(prepared.audio_feat[-1], dtype=np.float32),
            position=stop,
        )

    def _build_slice_embeddings(
        self,
        *,
        prepared: HybridPreparedInputs,
        locenc_hidden: np.ndarray,
        start: int,
        stop: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """计算区间 ``[start, stop)`` 的文本嵌入、音频投影嵌入与列向量掩码。"""
        assert self.embedding_table is not None and self.gpu_ops is not None
        text_emb = self.embedding_table.lookup(prepared.text_token[start:stop])
        feat_emb = self.gpu_ops.linear(LINEAR_ENC_TO_LM, locenc_hidden[start:stop])
        text_mask = prepared.text_mask[start:stop].astype(np.float32, copy=False)[:, None]
        feat_mask = prepared.feat_mask[start:stop].astype(np.float32, copy=False)[:, None]
        return text_emb, feat_emb, text_mask, feat_mask

    def _resolve_prepared_locenc(self, prepared: HybridPreparedInputs) -> np.ndarray:
        """优先消费 ``create_voice`` 预编码缓存的 ``locenc_hidden``，缺失时回退现算。"""
        if prepared.locenc_hidden is not None:
            return np.asarray(prepared.locenc_hidden, dtype=np.float32)
        assert self.input_builder is not None
        return self.input_builder.encode_audio_feat(prepared.audio_feat)

    @staticmethod
    def _stash_and_clear_stage(stage: AutoregressiveStage) -> None:
        """在非参考请求清理显存前保留热前缀到主机温态缓存，并轻重置工作上下文。"""
        active_key = stage.prefix_cache.active_key
        if active_key is not None and stage.prefix_cache.max_host_bytes > 0:
            active_pos = stage.context.seq_pos_max(0)
            if active_pos >= 0:
                stage.prefix_cache.save_to_host(active_key, 0, active_pos + 1)
        stage.prefix_cache.invalidate_vram()
        stage.context.clear_memory()

    def _decode_single_patch(
        self,
        *,
        lm_hidden: np.ndarray,
        residual_hidden: np.ndarray,
        prefix_patch: np.ndarray,
        inference_timesteps: int,
        cfg_value: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """执行单 patch ``LocDiT + CFM`` 扩散求解与停止预测头前向。"""
        assert self.gpu_ops is not None and self.flow_dit is not None
        assert self._dit_hidden_buf is not None and self._dit_cond_buf is not None and self._linear_dims is not None

        lm_proj = self.gpu_ops.linear(LINEAR_LM_TO_DIT, np.asarray(lm_hidden, dtype=np.float32).reshape(1, -1))
        res_proj = self.gpu_ops.linear(LINEAR_RES_TO_DIT, np.asarray(residual_hidden, dtype=np.float32).reshape(1, -1))
        split = self._linear_dims.lm_to_dit_out
        self._dit_hidden_buf[:, :split] = lm_proj
        self._dit_hidden_buf[:, split:] = res_proj
        self._dit_cond_buf[0] = np.asarray(prefix_patch, dtype=np.float32).transpose(1, 0)

        with self._onnx_compute_lock:
            latent_bcp = self.flow_dit.solve_patch(
                mu=self._dit_hidden_buf,
                cond=self._dit_cond_buf,
                timesteps=int(inference_timesteps),
                cfg_value=float(cfg_value),
                use_cfg_zero_star=True,
                rng=rng,
            )
        curr_patch = np.ascontiguousarray(latent_bcp[0].transpose(1, 0), dtype=np.float32)
        stop_logits = predict_stop_logits(self.gpu_ops, lm_hidden)
        return curr_patch, stop_logits

    def _encode_patch_for_next_step(self, patch: np.ndarray) -> np.ndarray:
        """将当前生成的 ``[P, D]`` patch 经 ``LocEnc``（CUDA Graph 快路径）编回 LM 嵌入空间。"""
        assert self.locenc_runner is not None and self.gpu_ops is not None
        patch_4d = np.ascontiguousarray(patch[None, None, ...], dtype=np.float32)
        with self._onnx_compute_lock:
            outputs = self.locenc_runner.run({"patches": patch_4d})
            locenc_hidden = np.asarray(next(iter(outputs.values())), dtype=np.float32).reshape(1, -1)
        return self.gpu_ops.linear(LINEAR_ENC_TO_LM, locenc_hidden).reshape(-1)

    def _validate_adapter_stages(self, mounts: Sequence[MountedAdapter]) -> None:
        """校验所有待挂载适配器均属于 VoxCPM2 声明的逻辑阶段。"""
        for mount in mounts:
            if self._apple_worker is not None and mount.stage_id == "locdit":
                raise ValueError("apple_mixed 不支持 LocDiT LoRA，请用 precision='lossless'")
            if mount.stage_id not in SUPPORTED_ADAPTER_STAGES:
                raise ValueError(
                    f"voxcpm2-gguf 不支持的适配器阶段 {mount.stage_id!r}，允许值为 {SUPPORTED_ADAPTER_STAGES}。"
                )

    def _record_known_adapter(self, mount: MountedAdapter) -> None:
        """登记音色标识到缓存键的索引，供 ``evict_adapter`` 精准清理。"""
        voice_prefix = mount.adapter_id.split(":", 1)[0]
        key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
        self._known_adapter_keys.setdefault(voice_prefix, set()).add(key)
        self._known_adapter_keys.setdefault(mount.adapter_id, set()).add(key)

    def _collect_matching_adapter_keys(self, voice_id: str) -> set[AdapterKey]:
        """收集与指定 ``voice_id`` 关联的全部缓存键并从索引中移除。"""
        keys = set(self._known_adapter_keys.pop(voice_id, set()))
        for registered_id in list(self._known_adapter_keys):
            if registered_id.startswith(f"{voice_id}:"):
                keys.update(self._known_adapter_keys.pop(registered_id, set()))
        return keys

    def shutdown(self) -> None:
        """严格按资源生命周期契约 §6 逆序幂等释放全部原生与显存资源。

        若当前仍有活动流式合成请求，先发出取消信号后拒绝释放并抛出 ``RuntimeError``
        （不置 ``_closed``、不释放任何底层原生句柄），防止与在途 AR/Vocoder 线程发生 use-after-free。

        Raises:
            RuntimeError: 存在尚未关闭的活动音频生成器时抛出。
        """
        if self._closed:
            return

        # 1. 先向在途请求发出取消信号，再非阻塞尝试获取请求锁；若仍有活动流则立刻拒绝销毁。
        active_token = self._active_cancel_token
        if active_token is not None:
            active_token.cancel()
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("VoxCPM2GGUFRuntime 仍有活动合成请求，请先关闭音频生成器再执行 shutdown。")

        try:
            if self._closed:
                return
            with self._onnx_compute_lock:
                self._release_resources_locked()
        finally:
            self._request_lock.release()

    def _release_resources_locked(self) -> None:
        """在已持有请求锁与 ONNX 计算锁的前提下按契约 §6 严格逆序释放全部资源。"""
        # 2. 先关闭流水线（排空并退出持久 Vocoder 线程）；若仍报错说明存在并发违规，拒绝继续破坏底层句柄。
        if self.pipeline is not None:
            self.pipeline.close()
            self.pipeline = None
        self._closed = True

        if self.vocoder is not None:
            self._safe_close(self.vocoder)
            self.vocoder = None

        # 3-4. 释放双 LM 前缀缓存、卸载 LoRA 并关闭 LlamaContext。
        for attr in ("residual_stage", "base_stage"):
            self._safe_close_attr(attr)

        # 5. 清空 GGUF 与 ONNX 适配器池。
        for attr in ("residual_adapter_pool", "base_adapter_pool", "_ort_lora_manager"):
            pool = getattr(self, attr, None)
            if pool is not None:
                self._safe_clear(pool)
                setattr(self, attr, None)
        self._known_adapter_keys.clear()
        self._active_adapter_ids = ()

        # 6. 关闭 FlowDiT、其余 ONNX 执行器、LlamaModel、GpuLinearOps 与词嵌入映射。
        for attr in (
            "flow_dit",
            "locdit_base_runner",
            "locenc_runner",
            "audio_encoder_runner",
            "residual_model",
            "base_model",
            "gpu_ops",
            "embedding_table",
        ):
            self._safe_close_attr(attr)

        if self._apple_worker is not None:
            self._apple_worker.close()
            self._apple_worker = None
        self.input_builder = None
        self.text_tokenizer = None

        # 7. 最后排空并销毁 CUDA 非阻塞流及其托管锁页主机缓冲。
        for attr in ("_vocoder_stream", "_compute_stream"):
            self._safe_close_attr(attr)

    def _safe_close_attr(self, attr: str) -> None:
        """安全关闭指定属性持有的资源并置空引用。"""
        resource = getattr(self, attr, None)
        if resource is not None:
            self._safe_close(resource)
            setattr(self, attr, None)

    @staticmethod
    def _safe_close(resource: Any) -> None:
        """容错调用单个资源的 ``close()``，防止单项异常阻断剩余原生句柄回收。"""
        try:
            resource.close()
        except Exception:
            pass

    @staticmethod
    def _safe_clear(pool: Any) -> None:
        """容错调用适配器池的 ``clear()``。"""
        try:
            pool.clear()
        except Exception:
            pass


__all__ = [
    "CONFIG_PATH",
    "SUPPORTED_ADAPTER_STAGES",
    "VoxCPM2GGUFConfig",
    "VoxCPM2GGUFRuntime",
    "load_voxcpm2_config",
]
