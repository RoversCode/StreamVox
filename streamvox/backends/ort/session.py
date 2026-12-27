"""统一 ONNX Runtime 1.21.1 会话工厂、严禁回退校验与 BF16 资产选择门禁。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from streamvox_runtime import (
    ensure_single_onnxruntime_distribution,
    initialize_nvidia_runtime,
)

from ..cuda import cuda_graph_guard
from ..device import PrecisionPolicy, _is_tensorrt_library_loadable


@dataclass(frozen=True, slots=True)
class OrtSessionConfig:
    """按 Stage 细粒度定制的 ONNX Runtime 会话配置。"""

    backend: Literal["cpu", "cuda", "dml", "tensorrt"]
    device_id: int = 0
    intra_op_threads: int = 0
    inter_op_threads: int = 1
    allow_spinning: bool = False
    enable_mem_pattern: bool = False
    deterministic_compute: bool = False
    use_tf32: bool = False
    enable_cuda_graph: bool = False
    cuda_stream_ptr: int | None = None
    disable_cpu_fallback: bool = True
    arena_extend_strategy: str = "kSameAsRequested"
    cudnn_conv_algo_search: str = "HEURISTIC"
    cudnn_conv_use_max_workspace: bool = False
    external_cpu_initializers: dict[str, np.ndarray] | None = None
    cudnn_conv1d_pad_to_nc1d: bool = False

    def device_sync_scope(self) -> AbstractContextManager[None]:
        """TensorRT 会话也注册 CUDA EP，两个后端都可能同步整个设备。"""
        if self.backend in {"cuda", "tensorrt"}:
            return cuda_graph_guard(self.device_id).may_synchronize()
        return nullcontext()


class OrtSessionFactory:
    """全局唯一的 ONNX Runtime 会话创建工厂与安全门禁。"""

    @staticmethod
    def verify_session_provider(session: object, providers: Sequence[object]) -> None:
        """禁止 ONNX Runtime 初始化失败后静默回退到其他后端。

        Args:
            session: 刚创建的 ``InferenceSession`` 对象。
            providers: 请求的 provider 优先级列表。

        Raises:
            RuntimeError: 实际激活的主后端与请求不一致时抛出含 ``回退`` 字样的异常。
        """
        if not providers:
            return
        requested = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        actual = session.get_providers()  # type: ignore[attr-defined]
        if not actual or actual[0] != requested:
            raise RuntimeError(f"ONNX 后端初始化发生回退：请求 {requested}，实际 {actual}")
        session.disable_fallback()  # type: ignore[attr-defined]

    @staticmethod
    def create(model_path: Path, config: OrtSessionConfig) -> object:
        """按 Stage 配置创建并校验 ``onnxruntime.InferenceSession``。

        Args:
            model_path: 目标 ``.onnx`` 图文件路径。
            config: 后端、线程、确定性、TF32 与 CUDA Graph 等细粒度配置。

        Returns:
            已完成 provider 强校验的 ``onnxruntime.InferenceSession``。

        Raises:
            ValueError: 外部 CPU 权重错误传给非 CPU 会话，或后端名称非法。
            RuntimeError: 显式后端不可用（含 TensorRT 缺少 ``nvinfer_10``）或初始化发生回退。
        """
        if config.backend not in {"cpu", "cuda", "dml", "tensorrt"}:
            raise ValueError(f"不支持的 ONNX Runtime 后端：{config.backend!r}")
        if config.external_cpu_initializers and config.backend != "cpu":
            raise ValueError("external_cpu_initializers 只允许绑定到 CPU 会话。")

        ensure_single_onnxruntime_distribution()
        if config.backend in {"cuda", "tensorrt"}:
            initialize_nvidia_runtime(consumer="onnx_cuda", required=True)
        if config.backend == "tensorrt" and not _is_tensorrt_library_loadable():
            raise RuntimeError("ONNX TensorrtExecutionProvider 缺少 nvinfer_10 运行库，拒绝回退。")

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = bool(config.enable_mem_pattern)
        options.use_deterministic_compute = bool(config.deterministic_compute)
        if config.intra_op_threads > 0:
            options.intra_op_num_threads = int(config.intra_op_threads)
        if config.inter_op_threads > 0:
            options.inter_op_num_threads = int(config.inter_op_threads)

        spin_flag = "1" if config.allow_spinning else "0"
        options.add_session_config_entry("session.intra_op.allow_spinning", spin_flag)
        options.add_session_config_entry("session.inter_op.allow_spinning", spin_flag)

        if config.external_cpu_initializers:
            names = list(config.external_cpu_initializers)
            values = [
                ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(config.external_cpu_initializers[name]))
                for name in names
            ]
            options.add_external_initializers(names, values)

        providers = OrtSessionFactory._build_providers(config, options)
        # CUDAExecutionProvider 构造时会执行 cudaDeviceSynchronize，保护其他引擎正在捕获的图。
        with config.device_sync_scope():
            session = ort.InferenceSession(str(Path(model_path)), sess_options=options, providers=providers)
        OrtSessionFactory.verify_session_provider(session, providers)
        return session

    @staticmethod
    def _build_providers(config: OrtSessionConfig, options: object) -> list[object]:
        """根据配置构造 ONNX Runtime provider 列表与对应设备选项。"""
        if config.backend == "cpu":
            return ["CPUExecutionProvider"]

        if config.backend == "dml":
            return [
                ("DmlExecutionProvider", {"device_id": int(config.device_id)}),
                "CPUExecutionProvider",
            ]

        cuda_options: dict[str, object] = {
            "device_id": int(config.device_id),
            "arena_extend_strategy": config.arena_extend_strategy,
            "cudnn_conv_algo_search": config.cudnn_conv_algo_search,
            "cudnn_conv_use_max_workspace": "1" if config.cudnn_conv_use_max_workspace else "0",
            # ORT 1.21.1 CUDA EP 默认开启 TF32，必须按配置显式声明，避免无意改变精度基线。
            "use_tf32": "1" if config.use_tf32 else "0",
        }
        if config.cudnn_conv1d_pad_to_nc1d:
            cuda_options["cudnn_conv1d_pad_to_nc1d"] = "1"
        if config.enable_cuda_graph:
            cuda_options["enable_cuda_graph"] = "1"
        if config.cuda_stream_ptr is not None:
            cuda_options["user_compute_stream"] = str(int(config.cuda_stream_ptr))

        if config.backend == "tensorrt":
            return [
                ("TensorrtExecutionProvider", {"device_id": int(config.device_id)}),
                ("CUDAExecutionProvider", cuda_options),
            ]

        if config.enable_cuda_graph and config.disable_cpu_fallback:
            # 纯 GPU 静态图（如 Breeze Mimi）严禁单节点落入 CPU EP，确保整图无切分捕获 CUDA Graph。
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")  # type: ignore[attr-defined]
            return [("CUDAExecutionProvider", cuda_options)]
        # 普通 CUDA 会话及含 Shape/Slice 辅助节点的 CUDA Graph 会话（disable_cpu_fallback=False）
        # 允许少量形状算子分区到 CPU EP，整会话级防回退由 verify_session_provider() 严格兜底。
        return [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]

    @staticmethod
    def select_variant_path(
        base_path: Path,
        *,
        backend: str,
        precision: PrecisionPolicy,
        variant_map: dict[str, Path] | None = None,
    ) -> Path:
        """按实际执行后端与精度门禁选择最合适的 ONNX 模型变体。

        ORT 1.21.1 在 CPU 与 DirectML 上不支持 BF16 MatMul，因此 CUDA BF16 变体
        严格限定在 ``backend == "cuda"`` 且 ``precision == PrecisionPolicy.NATIVE_BF16`` 时启用。

        Args:
            base_path: 默认 FP32/FP16 基础 ONNX 路径。
            backend: 当前解析后的 ONNX 后端（``cpu``/``cuda``/``dml``/``tensorrt``）。
            precision: 运行期精度策略。
            variant_map: 可选变体映射表（如 ``{"cuda_bf16": Path(...)}``）。

        Returns:
            最终应加载的 ONNX 文件路径。
        """
        base = Path(base_path)
        default_path = Path(variant_map["default"]) if variant_map and "default" in variant_map else base
        if backend != "cuda" or precision != PrecisionPolicy.NATIVE_BF16:
            return default_path

        candidate = (
            Path(variant_map["cuda_bf16"])
            if variant_map and "cuda_bf16" in variant_map
            else base.with_name(f"{base.stem}.cuda_bf16{base.suffix}")
        )
        if candidate.is_file():
            return candidate
        return default_path


__all__ = [
    "OrtSessionConfig",
    "OrtSessionFactory",
]
