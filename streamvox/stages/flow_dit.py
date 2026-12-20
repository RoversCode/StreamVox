"""提供连续隐空间流匹配扩散阶段（VoxCPM2 LocDiT），支持双图底座/Fixed-Slot LoRA 零空算切换。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from .base import MountedAdapter, compute_adapter_fingerprint

if TYPE_CHECKING:
    from ..backends.cuda import CudaStream
    from ..backends.ort.graph_runner import OrtGraphRunner, StatefulCudaGraphRunner
    from ..backends.ort.lora import OrtLoraManager
    from ..backends.ort.session import OrtSessionConfig


def _cfg_zero_star_scale(positive_flat: np.ndarray, negative_flat: np.ndarray) -> np.ndarray:
    """计算 CFG-Zero-Star 的逐样本最优投影缩放系数。"""
    dot_product = np.sum(positive_flat * negative_flat, axis=1, keepdims=True)
    squared_norm = np.sum(negative_flat * negative_flat, axis=1, keepdims=True) + 1e-8
    return dot_product / squared_norm


def _default_load_slot_tensors(path: Path) -> dict[str, np.ndarray]:
    """默认按内置零依赖 safetensors 解码器读取 Fixed-Slot LoRA 权重。"""
    from ..assets.safetensors_io import load_safetensors

    tensors, _meta = load_safetensors(path, mmap=False)
    return tensors


class FlowDiTStage:
    """连续隐空间流匹配（LocDiT）Euler 扩散阶段。

    设计意图：
    1. 独立于离散码本 ``DepthPredictorStage``，自然承载 VoxCPM2 连续扩散与 CFG-Zero-Star；
    2. 严守 #17 实证结论：**无 LoRA 时运行无槽纯底座图，避免 ``scale=0`` 仍白算全部 LoRA 线性分支**；
       仅当挂载 ``onnx_fixed_slot`` 适配器时切换至 Fixed-Slot 图并覆写固定地址槽位（零 CUDA Graph 重捕），
       挂载 ``onnx_adapter`` 时走 ORT 1.21.1 原生 ``RunOptions.add_active_adapter``；
    3. 复用双倍批次（CFG）输入缓冲，``mu`` 与 ``cond`` 在每轮 9 步 Euler 中仅填充一次。

    Args:
        stage_id: 逻辑阶段标识（通常为 ``locdit``）。
        estimator_path: 纯底座估计器 ONNX 路径。
        session_config: ORT 会话配置。
        stream: 可选专用 CUDA 流。
        lora_manager: 可选 ONNX LoRA 管理器。
        fixed_slot_estimator_path: 可选带 Fixed-Slot LoRA 输入的估计器 ONNX 路径。
        base_runner: 可选已构造的底座执行器（用于依赖注入或单元测试）。
        base_solver: 可选的整段 Euler 求解函数。共享噪声、时间网格与 CFG 参数。
        fixed_slot_runner_factory: 可选 Fixed-Slot 执行器工厂（懒加载或单元测试注入）。
        slot_tensor_loader: 可选 Fixed-Slot 权重读取器，默认读取 safetensors。
    """

    def __init__(
        self,
        *,
        stage_id: str,
        estimator_path: Path,
        session_config: OrtSessionConfig | None = None,
        stream: CudaStream | None = None,
        lora_manager: OrtLoraManager | None = None,
        fixed_slot_estimator_path: Path | None = None,
        base_runner: Any | None = None,
        base_solver: Callable[..., np.ndarray] | None = None,
        fixed_slot_runner_factory: Callable[[Path], Any] | None = None,
        slot_tensor_loader: Callable[[Path], dict[str, np.ndarray]] | None = None,
    ) -> None:
        self.stage_id = stage_id
        self._base_solver = base_solver
        self.estimator_path = Path(estimator_path)
        self._session_config = session_config
        self._stream = stream
        self._lora_manager = lora_manager
        self.fixed_slot_estimator_path = None if fixed_slot_estimator_path is None else Path(fixed_slot_estimator_path)
        self._fixed_slot_runner_factory = fixed_slot_runner_factory
        self._slot_tensor_loader = slot_tensor_loader or _default_load_slot_tensors

        if base_runner is not None:
            self._base_runner: Any = base_runner
        else:
            if session_config is None:
                raise ValueError("未注入 base_runner 时必须提供 session_config。")
            from ..backends.ort.graph_runner import OrtGraphRunner

            self._base_runner = OrtGraphRunner(self.estimator_path, session_config, stream=stream)

        self._fixed_slot_runner: Any | None = None
        self._active_mode: str = "base"  # "base" | "ort_adapter" | "fixed_slot"
        self._active_run_options: Any | None = None
        self._adapter_fingerprint: str = "base"
        self._t_span_cache: dict[int, np.ndarray] = {}

        # 复用双倍批次工作缓冲，消除每步临时数组分配。
        self._buf_shape: tuple[int, int, int, int] | None = None
        self._x_in: np.ndarray | None = None
        self._mu_in: np.ndarray | None = None
        self._t_in: np.ndarray | None = None
        self._dt_in: np.ndarray | None = None
        self._cond_in: np.ndarray | None = None
        self._closed = False

    @property
    def adapter_fingerprint(self) -> str:
        """返回当前激活的扩散适配器指纹。"""
        return self._adapter_fingerprint

    @property
    def active_execution_mode(self) -> str:
        """返回当前实际调度的执行路径（``base`` / ``ort_adapter`` / ``fixed_slot``）。"""
        return self._active_mode

    def solve_patch(
        self,
        *,
        mu: np.ndarray,
        cond: np.ndarray,
        timesteps: int,
        cfg_value: float,
        use_cfg_zero_star: bool,
        rng: np.random.Generator,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """执行整轮 CFM Euler 扩散步进，返回生成的连续隐空间 patch。

        Args:
            mu: 条件隐藏态，形状为 ``[B, mu_dim]``。
            cond: 前缀 patch 条件，形状为 ``[B, C, P]``。
            timesteps: 扩散总步数（如 VoxCPM2 默认 10）。
            cfg_value: Classifier-Free Guidance 缩放系数。
            use_cfg_zero_star: 是否启用 CFG-Zero-Star 跳过首零步并做投影最优缩放。
            rng: 当前请求独占的随机数生成器。
            noise: 可选外部提供的初始高斯噪声 ``[B, C, P]``（用于确定性对比测试）。

        Returns:
            形状为 ``[B, C, P]`` 的 ``float32`` 隐空间张量。
        """
        if self._closed:
            raise RuntimeError(f"FlowDiTStage({self.stage_id}) 已关闭。")
        if timesteps <= 0:
            raise ValueError("timesteps 必须为正整数。")

        mu_arr = np.asarray(mu, dtype=np.float32)
        cond_arr = np.asarray(cond, dtype=np.float32)
        if mu_arr.ndim != 2 or cond_arr.ndim != 3:
            raise ValueError(f"期望 mu=[B, D] 且 cond=[B, C, P]，实际收到 {mu_arr.shape} 与 {cond_arr.shape}。")
        if mu_arr.shape[0] != cond_arr.shape[0]:
            raise ValueError("mu 与 cond 的批次大小必须一致。")

        batch_size, channels, patch_size = (int(dim) for dim in cond_arr.shape)
        mu_dim = int(mu_arr.shape[1])
        self._ensure_buffers(batch_size, channels, patch_size, mu_dim)
        assert (
            self._x_in is not None
            and self._mu_in is not None
            and self._t_in is not None
            and self._dt_in is not None
            and self._cond_in is not None
        )

        if noise is not None:
            x = np.array(noise, dtype=np.float32, copy=True)
            if x.shape != (batch_size, channels, patch_size):
                raise ValueError(f"noise 形状不匹配：期望 {(batch_size, channels, patch_size)}，实际 {x.shape}。")
        else:
            x = self._sample_noise(rng, (batch_size, channels, patch_size))

        # mu、cond 与 dt 在单 patch 整轮 Euler 中保持恒定，只写入一次避免重复搬运。
        if self._base_solver is not None and self._active_mode == "base":
            solved = self._base_solver(
                x=x, t_span=self._get_t_span(timesteps), mu=mu_arr, cond=cond_arr,
                cfg_value=cfg_value, use_cfg_zero_star=use_cfg_zero_star,
            )
            return np.ascontiguousarray(solved, dtype=np.float32)

        self._cond_in[:batch_size] = cond_arr
        self._cond_in[batch_size:] = cond_arr
        self._mu_in[:batch_size] = mu_arr
        self._mu_in[batch_size:].fill(0.0)
        self._dt_in.fill(0.0)

        t_span = self._get_t_span(timesteps)
        current_t = float(t_span[0])
        current_dt = float(t_span[0] - t_span[1])
        zero_init_steps = max(1, int(len(t_span) * 0.04))

        for step in range(1, len(t_span)):
            if use_cfg_zero_star and step <= zero_init_steps:
                dphi_dt = np.zeros_like(x, dtype=np.float32)
            else:
                self._x_in[:batch_size] = x
                self._x_in[batch_size:] = x
                self._t_in.fill(current_t)

                velocity = self._run_estimator_step(
                    {
                        "x": self._x_in,
                        "mu": self._mu_in,
                        "t": self._t_in,
                        "cond": self._cond_in,
                        "dt": self._dt_in,
                    }
                )
                dphi_dt = velocity[:batch_size]
                cfg_dphi_dt = velocity[batch_size:]

                if use_cfg_zero_star:
                    st_star = _cfg_zero_star_scale(
                        dphi_dt.reshape(batch_size, -1),
                        cfg_dphi_dt.reshape(batch_size, -1),
                    ).reshape(batch_size, 1, 1)
                else:
                    st_star = 1.0
                dphi_dt = cfg_dphi_dt * st_star + float(cfg_value) * (dphi_dt - cfg_dphi_dt * st_star)

            x = x - current_dt * dphi_dt
            current_t = current_t - current_dt
            if step < len(t_span) - 1:
                current_dt = current_t - float(t_span[step + 1])

        return np.ascontiguousarray(x, dtype=np.float32)

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 ONNX LoRA 适配器；卸载时自动回切无槽纯底座图消除空算。"""
        if self._closed:
            raise RuntimeError(f"FlowDiTStage({self.stage_id}) 已关闭。")
        stage_mounts = tuple(
            mount
            for mount in mounts
            if mount.stage_id == self.stage_id and mount.format in {"onnx_adapter", "onnx_fixed_slot"}
        )
        new_fp = compute_adapter_fingerprint(stage_mounts)
        if new_fp == self._adapter_fingerprint:
            return

        if not stage_mounts or new_fp == "base":
            self._active_mode = "base"
            self._active_run_options = None
            self._adapter_fingerprint = "base"
            return

        if self._lora_manager is None:
            raise RuntimeError(f"FlowDiTStage({self.stage_id}) 未配置 OrtLoraManager，无法挂载 ONNX LoRA。")

        formats = {mount.format for mount in stage_mounts if round(mount.scale, 4) != 0.0}
        if not formats:
            self._active_mode = "base"
            self._active_run_options = None
            self._adapter_fingerprint = "base"
            return
        if len(formats) > 1:
            raise ValueError("同一 FlowDiTStage 不能同时混挂 onnx_adapter 与 onnx_fixed_slot。")
        active_format = next(iter(formats))

        if active_format == "onnx_fixed_slot":
            active_slots = [mount for mount in stage_mounts if round(mount.scale, 4) != 0.0]
            if len(active_slots) != 1:
                raise ValueError("onnx_fixed_slot 模式每次仅支持挂载单个槽位权重包。")
            mount = active_slots[0]
            runner = self._get_or_create_fixed_slot_runner()
            tensors = self._slot_tensor_loader(mount.path)
            self._lora_manager.apply_fixed_slots(runner, tensors, mount.scale)
            self._active_mode = "fixed_slot"
            self._active_run_options = None
            self._adapter_fingerprint = new_fp
            return

        from ..backends.llama.lora import AdapterKey

        keys = []
        for mount in stage_mounts:
            if round(mount.scale, 4) == 0.0:
                continue
            key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
            self._lora_manager.load_ort_adapter(key, mount.path)
            keys.append(key)
        self._active_run_options = self._lora_manager.build_run_options(keys)
        self._active_mode = "ort_adapter"
        self._adapter_fingerprint = new_fp

    def unmount_adapters(self) -> None:
        """卸载扩散阶段 LoRA 并切回无槽纯底座执行路径。"""
        self.mount_adapters(())

    def close(self) -> None:
        """幂等释放底座与 Fixed-Slot 执行器资源。"""
        if self._closed:
            return
        self._closed = True
        self._base_solver = None
        self._active_run_options = None
        self._active_mode = "base"
        self._adapter_fingerprint = "base"
        if self._fixed_slot_runner is not None:
            self._fixed_slot_runner.close()
            self._fixed_slot_runner = None
        if self._base_runner is not None:
            self._base_runner.close()
            self._base_runner = None

    def _get_or_create_fixed_slot_runner(self) -> Any:
        """懒加载 Fixed-Slot 执行器，避免纯底座用户白付额外显存和构图开销。"""
        if self._fixed_slot_runner is not None:
            return self._fixed_slot_runner
        if self.fixed_slot_estimator_path is None:
            raise RuntimeError(f"FlowDiTStage({self.stage_id}) 未配置 fixed_slot_estimator_path。")
        if self._fixed_slot_runner_factory is not None:
            self._fixed_slot_runner = self._fixed_slot_runner_factory(self.fixed_slot_estimator_path)
            return self._fixed_slot_runner
        if self._session_config is None:
            raise RuntimeError("创建 Fixed-Slot 执行器需要提供 session_config。")
        from ..backends.ort.graph_runner import OrtGraphRunner

        self._fixed_slot_runner = OrtGraphRunner(
            self.fixed_slot_estimator_path,
            self._session_config,
            stream=self._stream,
        )
        return self._fixed_slot_runner

    def _run_estimator_step(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """按当前激活模式分派单步估计器前向，兼容 OrtGraphRunner 与 StatefulCudaGraphRunner。"""
        if self._active_mode == "fixed_slot":
            runner = self._fixed_slot_runner
            if runner is None:
                raise RuntimeError("Fixed-Slot 执行器未初始化。")
            outputs = self._invoke_runner(runner, feeds, run_options=None)
        else:
            outputs = self._invoke_runner(self._base_runner, feeds, run_options=self._active_run_options)

        first_value = next(iter(outputs.values()))
        if not isinstance(first_value, np.ndarray) and hasattr(first_value, "numpy"):
            first_value = first_value.numpy()
        return np.asarray(first_value, dtype=np.float32)

    @staticmethod
    def _invoke_runner(runner: Any, feeds: dict[str, np.ndarray], *, run_options: Any) -> dict[str, Any]:
        """透明适配 ``StatefulCudaGraphRunner.step`` 与 ``OrtGraphRunner.run``。"""
        if run_options is None and hasattr(runner, "step"):
            output_names = getattr(runner, "output_names", ())
            return runner.step(feeds, copy_outputs_to_host=output_names)
        return runner.run(feeds, run_options=run_options)

    def _ensure_buffers(self, batch_size: int, channels: int, patch_size: int, mu_dim: int) -> None:
        """按形状缓存并复用 CFG 双倍批次输入数组。"""
        shape_key = (batch_size, channels, patch_size, mu_dim)
        if self._buf_shape == shape_key:
            return
        doubled = batch_size * 2
        self._buf_shape = shape_key
        self._x_in = np.empty((doubled, channels, patch_size), dtype=np.float32)
        self._mu_in = np.empty((doubled, mu_dim), dtype=np.float32)
        self._t_in = np.empty((doubled,), dtype=np.float32)
        self._dt_in = np.zeros((doubled,), dtype=np.float32)
        self._cond_in = np.empty((doubled, channels, patch_size), dtype=np.float32)

    def _get_t_span(self, timesteps: int) -> np.ndarray:
        """生成并缓存 VoxCPM2 CFM 时间网格。"""
        cached = self._t_span_cache.get(timesteps)
        if cached is not None:
            return cached
        t_span = np.linspace(1.0, 0.0, timesteps + 1, dtype=np.float32)
        t_span = t_span + (np.cos(np.pi / 2.0 * t_span) - 1.0 + t_span)
        result = np.ascontiguousarray(t_span, dtype=np.float32)
        self._t_span_cache[timesteps] = result
        return result

    @staticmethod
    def _sample_noise(rng: np.random.Generator, shape: tuple[int, int, int]) -> np.ndarray:
        """生成标准正态 ``float32`` 初始扩散噪声。"""
        try:
            return rng.standard_normal(shape, dtype=np.float32)
        except TypeError:
            return rng.standard_normal(shape).astype(np.float32, copy=False)
