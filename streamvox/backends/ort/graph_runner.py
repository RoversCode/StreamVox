"""通用 ONNX 图执行器与固定形状 CUDA Graph 执行器（支持有状态双图 Ping-Pong 与无状态单图）。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from threading import get_ident
from typing import Sequence

import numpy as np

from ..cuda import CudaStream, PinnedBuffer
from .session import OrtSessionConfig, OrtSessionFactory


@dataclass(frozen=True, slots=True)
class StateTensorSpec:
    """有状态流式图（声码器或静态 KV）的单个循环状态张量规格。"""

    input_name: str
    output_name: str
    shape: tuple[int, ...]
    dtype: np.dtype

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(dim) for dim in self.shape))
        object.__setattr__(self, "dtype", np.dtype(self.dtype))


def _as_numpy(value: object) -> np.ndarray:
    """仅在需要主机数组时从 OrtValue 取回数据。"""
    return value if isinstance(value, np.ndarray) else np.asarray(value.numpy())  # type: ignore[attr-defined]


class OrtGraphRunner:
    """通用 ONNX 图执行器，支持 CPU/DML 标准执行与 CUDA 零拷贝 IO Binding。"""

    def __init__(
        self,
        model_path: Path,
        config: OrtSessionConfig,
        *,
        stream: CudaStream | None = None,
    ) -> None:
        self.backend = config.backend
        self.device_id = int(config.device_id)
        self._stream = stream
        # 持有外部 CPU 权重引用，保证会话存活期间底层缓冲不被垃圾回收。
        self._external_cpu_initializers = dict(config.external_cpu_initializers or {})
        effective_config = (
            replace(config, cuda_stream_ptr=stream.address)
            if stream is not None and config.backend == "cuda" and config.cuda_stream_ptr is None
            else config
        )
        self.session = OrtSessionFactory.create(model_path, effective_config)
        self._inputs = list(self.session.get_inputs())  # type: ignore[attr-defined]
        self._outputs = list(self.session.get_outputs())  # type: ignore[attr-defined]
        self.providers = tuple(str(item) for item in self.session.get_providers())  # type: ignore[attr-defined]
        self.input_names = tuple(item.name for item in self._inputs)
        self.output_names = tuple(item.name for item in self._outputs)
        self._closed = False

    def run(
        self,
        feeds: dict[str, object],
        *,
        keep_outputs_on_device: bool = False,
        run_options: object | None = None,
    ) -> dict[str, object]:
        """执行一次前向推理；CUDA 路径默认走 IO Binding 并可选将输出留在显存。

        Args:
            feeds: 输入名到 ``np.ndarray`` 或 ``OrtValue`` 的映射。
            keep_outputs_on_device: CUDA 下为 True 时直接返回显存 ``OrtValue``，避免 D2H 往返。
            run_options: 可选 ``ort.RunOptions``（用于挂载动态 ``LoraAdapter`` 等）。

        Returns:
            输出名到 ``np.ndarray`` 或显存 ``OrtValue`` 的字典。
        """
        if self._closed or self.session is None:
            raise RuntimeError("OrtGraphRunner 已经关闭。")

        if self.backend != "cuda":
            host_feeds = {name: _as_numpy(val) for name, val in feeds.items()}
            if run_options is None:
                outputs = self.session.run(None, host_feeds)  # type: ignore[attr-defined]
            else:
                outputs = self.session.run(None, host_feeds, run_options=run_options)  # type: ignore[attr-defined]
            return dict(zip(self.output_names, outputs, strict=True))

        binding = self.session.io_binding()  # type: ignore[attr-defined]
        # 保活非连续视图转换出的临时连续主机数组，防止 run_with_iobinding 期间被回收成悬垂指针。
        kept_cpu_arrays: list[np.ndarray] = []
        for name, value in feeds.items():
            if isinstance(value, np.ndarray):
                contiguous = np.ascontiguousarray(value)
                kept_cpu_arrays.append(contiguous)
                binding.bind_cpu_input(name, contiguous)
            else:
                binding.bind_ortvalue_input(name, value)

        output_device = "cuda" if keep_outputs_on_device else "cpu"
        output_device_id = self.device_id if keep_outputs_on_device else 0
        for name in self.output_names:
            binding.bind_output(name, output_device, output_device_id)

        if run_options is None:
            self.session.run_with_iobinding(binding)  # type: ignore[attr-defined]
        else:
            self.session.run_with_iobinding(binding, run_options)  # type: ignore[attr-defined]
        binding.synchronize_outputs()
        kept_cpu_arrays.clear()
        values = binding.get_outputs() if keep_outputs_on_device else binding.copy_outputs_to_cpu()
        return dict(zip(self.output_names, values, strict=True))

    def close(self) -> None:
        """按元数据、会话、外部权重的顺序幂等释放资源。"""
        if self._closed:
            return
        self._closed = True
        self._inputs = []
        self._outputs = []
        self.session = None
        self._external_cpu_initializers = {}


class StatefulCudaGraphRunner:
    """固定形状 CUDA Graph 执行器，统一支持有状态双图 Ping-Pong 与无状态单图模式。

    核心能力：
    1. **有状态双图 Ping-Pong**（``state_specs`` 非空，如 Breeze Mimi、VoxCPM2 AudioVAE）：
       使用 ``gpu_graph_id=0``（槽位 A → 槽位 B）与 ``gpu_graph_id=1``（槽位 B → 槽位 A）
       交替重放，消除每帧状态 D2D 回拷、帧 0 主机零填充与跨流整卡同步；
    2. **无状态单图模式**（``state_specs=()``，如 VoxCPM2 LocDiT / LocEnc）：
       仅构建 1 套固定显存绑定与 ``gpu_graph_id=0``，无需前置状态重置即可直接执行；
    3. **常驻输入去重**（``constant_input_names`` + ``update_constant_inputs``）：
       同一扩散/推理轮次内恒定不变的张量（如 9 步 Euler 中的 ``mu``/``cond``/``dt``）仅执行一次 H2D；
    4. **动态形状回退与外部 RunOptions**（``run()``）：
       对变长批输入在同一会话上以 ``gpu_graph_id=-1`` 走独立 ``CudaStream`` IO Binding 执行，
       与预捕获图 0/1 共存不干扰；传入外部 ``run_options`` 时懒创建非图 ``OrtGraphRunner`` 执行。

    Args:
        model_path: 目标 ONNX 图文件路径。
        config: 基础 ORT 会话配置（尊重 ``config.disable_cpu_fallback``）。
        stream: 绑定的独立非阻塞 ``CudaStream``。
        input_specs: 非状态输入名到 ``(shape, dtype)`` 的固定规格映射。
        output_specs: 非状态输出名到 ``(shape, dtype)`` 的固定规格映射。
        state_specs: 可选循环状态张量规格序列；为空时运行无状态单图模式。
        fixed_slot_lora_specs: 可选 Fixed-Slot LoRA 槽位规格映射。
        constant_input_names: 同轮次内通常恒定的输入名集合，变化时才执行 H2D。
        enforce_single_thread: 是否强制预热与执行位于同一持久线程；缺省时有状态为 True、无状态为 False。
    """

    def __init__(
        self,
        model_path: Path,
        config: OrtSessionConfig,
        *,
        stream: CudaStream,
        input_specs: dict[str, tuple[tuple[int, ...], np.dtype | type]],
        output_specs: dict[str, tuple[tuple[int, ...], np.dtype | type]],
        state_specs: Sequence[StateTensorSpec] = (),
        fixed_slot_lora_specs: dict[str, tuple[tuple[int, ...], np.dtype | type]] | None = None,
        constant_input_names: Sequence[str] = (),
        enforce_single_thread: bool | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._base_config = config
        self._stream = stream
        self.device_id = int(stream.device_id)
        self._input_specs = {
            name: (tuple(int(d) for d in shape), np.dtype(dtype)) for name, (shape, dtype) in input_specs.items()
        }
        self._output_specs = {
            name: (tuple(int(d) for d in shape), np.dtype(dtype)) for name, (shape, dtype) in output_specs.items()
        }
        unknown_constants = [name for name in constant_input_names if name not in self._input_specs]
        if unknown_constants:
            raise ValueError(f"constant_input_names 包含未声明的输入：{unknown_constants}")
        self._constant_input_names = frozenset(constant_input_names)
        self._constant_uploaded: set[str] = set()
        self.h2d_upload_counts: dict[str, int] = {name: 0 for name in self._input_specs}
        self._state_specs: tuple[StateTensorSpec, ...] = ()
        self._fixed_slot_specs = {
            name: (tuple(int(d) for d in shape), np.dtype(dtype))
            for name, (shape, dtype) in (fixed_slot_lora_specs or {}).items()
        }
        self._enforce_single_thread = bool(state_specs) if enforce_single_thread is None else bool(enforce_single_thread)

        self.session: object | None = None
        self._fallback_runner: OrtGraphRunner | None = None
        self._inputs_meta: list[object] = []
        self._outputs_meta: list[object] = []
        self.providers: tuple[str, ...] = ()
        self.input_names: tuple[str, ...] = ()
        self.output_names: tuple[str, ...] = tuple(self._output_specs.keys())
        self._device_inputs: dict[str, object] = {}
        self._device_outputs: dict[str, object] = {}
        self._state_slot_a: dict[str, object] = {}
        self._state_slot_b: dict[str, object] = {}
        self._fixed_slot_buffers: dict[str, object] = {}
        self._host_inputs: dict[str, PinnedBuffer] = {}
        self._host_outputs: dict[str, PinnedBuffer] = {}
        self._host_states: dict[str, PinnedBuffer] = {}
        self._host_fixed_slots: dict[str, PinnedBuffer] = {}
        self._binding_0: object | None = None
        self._binding_1: object | None = None
        self._run_options_0: object | None = None
        self._run_options_1: object | None = None
        self._dynamic_run_options: object | None = None
        self._active_slot = 0
        self._thread_id: int | None = None
        self._warmed_up = False
        self._initialized = False
        self._failed = False
        self._closed = False

        try:
            import onnxruntime as ort

            # 尊重调用方传入的 disable_cpu_fallback：纯 GPU 图保持 True，含 Shape/Slice 辅助节点图设为 False。
            graph_config = replace(
                config,
                backend="cuda",
                device_id=self.device_id,
                enable_cuda_graph=True,
                cuda_stream_ptr=stream.address,
            )
            self.session = OrtSessionFactory.create(self._model_path, graph_config)
            self._inputs_meta = list(self.session.get_inputs())  # type: ignore[attr-defined]
            self._outputs_meta = list(self.session.get_outputs())  # type: ignore[attr-defined]
            self.providers = tuple(str(p) for p in self.session.get_providers())  # type: ignore[attr-defined]
            self.input_names = tuple(str(item.name) for item in self._inputs_meta)  # type: ignore[attr-defined]
            self._state_specs = self._resolve_state_specs(state_specs)
            self._allocate_buffers(ort)

            self._binding_0 = self._create_binding(self._state_slot_a, self._state_slot_b)
            self._run_options_0 = self._create_graph_run_options(ort, "0")
            if self._state_specs:
                # 有状态模式预建双套固定显存地址绑定实现无拷贝乒乓重放，避免每帧状态 D2D 回拷。
                self._binding_1 = self._create_binding(self._state_slot_b, self._state_slot_a)
                self._run_options_1 = self._create_graph_run_options(ort, "1")
            else:
                # 无状态单图模式无循环状态，无需前置 reset 即可直接执行。
                self._initialized = True
            # 变长输入回退路径在同一会话上用 gpu_graph_id=-1 绕过图捕获，不干扰预捕获图 0/1。
            self._dynamic_run_options = self._create_graph_run_options(ort, "-1")
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(f"StatefulCudaGraphRunner 初始化失败后的清理发生异常：{cleanup_error}")
            raise

    def _resolve_state_specs(self, state_specs: Sequence[StateTensorSpec]) -> tuple[StateTensorSpec, ...]:
        """对齐状态输出名；当 ``output_name`` 为空时按会话输出表顺序自动匹配。"""
        actual_out_names = [str(item.name) for item in self._outputs_meta]  # type: ignore[attr-defined]
        state_offset = len(self._output_specs)
        resolved: list[StateTensorSpec] = []
        for idx, spec in enumerate(state_specs):
            if spec.output_name:
                resolved.append(spec)
                continue
            target_index = state_offset + idx
            if target_index >= len(actual_out_names):
                raise ValueError(f"状态 {spec.input_name} 缺少对应输出槽位（索引 {target_index} 越界）。")
            resolved.append(StateTensorSpec(spec.input_name, actual_out_names[target_index], spec.shape, spec.dtype))
        return tuple(resolved)

    def _allocate_buffers(self, ort: object) -> None:
        """一次性分配全部固定设备地址 ``OrtValue`` 与托管锁页主机缓冲。"""
        ort_value_cls = ort.OrtValue  # type: ignore[attr-defined]
        for name, (shape, dtype) in self._input_specs.items():
            self._device_inputs[name] = ort_value_cls.ortvalue_from_shape_and_type(
                list(shape), dtype.type, "cuda", self.device_id
            )
            self._host_inputs[name] = self._stream.allocate_host(shape, dtype)

        for name, (shape, dtype) in self._output_specs.items():
            self._device_outputs[name] = ort_value_cls.ortvalue_from_shape_and_type(
                list(shape), dtype.type, "cuda", self.device_id
            )
            self._host_outputs[name] = self._stream.allocate_host(shape, dtype)

        for spec in self._state_specs:
            self._state_slot_a[spec.input_name] = ort_value_cls.ortvalue_from_shape_and_type(
                list(spec.shape), spec.dtype.type, "cuda", self.device_id
            )
            self._state_slot_b[spec.input_name] = ort_value_cls.ortvalue_from_shape_and_type(
                list(spec.shape), spec.dtype.type, "cuda", self.device_id
            )
            self._host_states[spec.input_name] = self._stream.allocate_host(spec.shape, spec.dtype)

        for name, (shape, dtype) in self._fixed_slot_specs.items():
            self._fixed_slot_buffers[name] = ort_value_cls.ortvalue_from_shape_and_type(
                list(shape), dtype.type, "cuda", self.device_id
            )
            self._host_fixed_slots[name] = self._stream.allocate_host(shape, dtype)

    def _create_binding(self, in_states: dict[str, object], out_states: dict[str, object]) -> object:
        """为指定状态读写槽位构建固定地址 IoBinding。"""
        binding = self.session.io_binding()  # type: ignore[attr-defined]
        for name, device_val in self._device_inputs.items():
            binding.bind_ortvalue_input(name, device_val)
        for name, device_val in self._fixed_slot_buffers.items():
            binding.bind_ortvalue_input(name, device_val)
        for name, device_val in self._device_outputs.items():
            binding.bind_ortvalue_output(name, device_val)
        for spec in self._state_specs:
            binding.bind_ortvalue_input(spec.input_name, in_states[spec.input_name])
            binding.bind_ortvalue_output(spec.output_name, out_states[spec.input_name])
        return binding

    @staticmethod
    def _create_graph_run_options(ort: object, graph_id: str) -> object:
        """创建指定 gpu_graph_id 且关闭默认整卡同步的 RunOptions。"""
        opts = ort.RunOptions()  # type: ignore[attr-defined]
        opts.add_run_config_entry("gpu_graph_id", graph_id)
        # 禁用 ORT 默认整卡同步，由调用方通过独立非阻塞 CudaStream 精准同步。
        opts.add_run_config_entry("disable_synchronize_execution_providers", "1")
        return opts

    @property
    def fixed_slot_specs(self) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
        """返回只读的 Fixed-Slot 槽位规格映射。"""
        return dict(self._fixed_slot_specs)

    def _guard_ready(self, *, require_thread: bool = True, require_initialized: bool = False) -> None:
        """卫语句校验关闭、故障状态、线程亲和性与状态初始化前置条件。"""
        if self._closed or self.session is None:
            raise RuntimeError("StatefulCudaGraphRunner 已经关闭。")
        if self._failed:
            raise RuntimeError("StatefulCudaGraphRunner 曾发生流同步失败，禁止复用残留缓冲。")
        if require_thread and self._enforce_single_thread and self._thread_id != get_ident():
            raise RuntimeError("StatefulCudaGraphRunner 必须在完成预热的同一持久工作线程上执行。")
        if require_initialized and not self._initialized:
            raise RuntimeError("StatefulCudaGraphRunner 尚未初始化状态，请先调用 reset_states_zero 或 load_initial_states。")

    def _zero_device_map(self, buffers: dict[str, object], host_mirror: dict[str, PinnedBuffer]) -> None:
        """通过纯 GPU cudaMemsetAsync 异步清零指定显存字典。"""
        for name, device_val in buffers.items():
            nbytes = host_mirror[name].nbytes
            if nbytes > 0:
                self._stream.memset_async(int(device_val.data_ptr()), 0, nbytes)  # type: ignore[attr-defined]

    def _synchronize_or_poison(self) -> None:
        """同步绑定流并在同步失败时立即置位故障毒化标志，阻断后续复用。"""
        try:
            self._stream.synchronize()
        except BaseException:
            # 同步失败无法确认设备是否仍在读写锁页缓冲，必须置故障位阻断后续复用。
            self._initialized = False
            self._constant_uploaded.clear()
            self._failed = True
            raise

    def warmup(self) -> None:
        """预捕获静态 CUDA Graph（无状态捕单图 0，有状态捕双图 0/1），消除首帧捕获抖动。"""
        self._guard_ready(require_thread=False)
        if self._enforce_single_thread and self._thread_id is not None and self._thread_id != get_ident():
            raise RuntimeError("StatefulCudaGraphRunner 预热与执行必须使用同一持久线程。")
        if self._warmed_up:
            return

        self._thread_id = get_ident()
        self._stream.activate()
        try:
            self._zero_device_map(self._device_inputs, self._host_inputs)
            self._zero_device_map(self._state_slot_a, self._host_states)
            self._zero_device_map(self._state_slot_b, self._host_states)
            self._zero_device_map(self._fixed_slot_buffers, self._host_fixed_slots)
            # 先后捕获 graph 0（及有状态模式下的 graph 1），正式请求首帧即可直接重放。
            self.session.run_with_iobinding(self._binding_0, self._run_options_0)  # type: ignore[attr-defined]
            if self._binding_1 is not None:
                self.session.run_with_iobinding(self._binding_1, self._run_options_1)  # type: ignore[attr-defined]
        except BaseException as error:
            self._thread_id = None
            self._drain_after_failure(error)
            self._initialized = False
            raise

        try:
            self._synchronize_or_poison()
        except BaseException:
            self._thread_id = None
            raise

        self._constant_uploaded.clear()
        self._active_slot = 0
        self._initialized = not bool(self._state_specs)
        self._warmed_up = True

    def reset_states_zero(self) -> None:
        """在 GPU 端通过 ``cudaMemsetAsync`` 零主机开销清零初始状态槽位 A。"""
        self._guard_ready(require_thread=self._thread_id is not None)
        self._stream.activate()
        self._zero_device_map(self._state_slot_a, self._host_states)
        self._active_slot = 0
        self._initialized = True

    def load_initial_states(self, host_states: dict[str, np.ndarray]) -> None:
        """将主机端预热状态通过锁页缓冲异步载入槽位 A。

        Args:
            host_states: 状态输入名到主机 ``np.ndarray`` 的完整映射。
        """
        self._guard_ready(require_thread=self._thread_id is not None)
        expected_names = {spec.input_name for spec in self._state_specs}
        if set(host_states.keys()) != expected_names:
            raise ValueError("load_initial_states 必须提供全部已声明状态张量。")

        self._stream.activate()
        try:
            for spec in self._state_specs:
                arr = np.asarray(host_states[spec.input_name])
                if arr.dtype != spec.dtype or tuple(arr.shape) != spec.shape:
                    raise ValueError(
                        f"状态 {spec.input_name} 形状或类型不匹配：预期 ({spec.shape}, {spec.dtype})，实际 ({arr.shape}, {arr.dtype})。"
                    )
                pinned = self._host_states[spec.input_name]
                np.copyto(pinned.array, arr)
                dst_ptr = int(self._state_slot_a[spec.input_name].data_ptr())  # type: ignore[attr-defined]
                self._stream.copy_h2d_async(dst_ptr, pinned.data_ptr, pinned.nbytes)
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        self._synchronize_or_poison()
        self._active_slot = 0
        self._initialized = True

    def update_constant_inputs(self, host_inputs: dict[str, np.ndarray]) -> None:
        """将声明为常驻的输入一次性异步 H2D 到固定显存槽，避免后续多步重复拷贝。

        Args:
            host_inputs: 常驻输入名到主机 ``np.ndarray`` 的映射，所有键必须已声明在
                ``constant_input_names`` 中。

        Raises:
            KeyError: 传入未声明为常驻输入的张量名。
            ValueError: 输入类型、形状或 dtype 与声明规格不匹配。
        """
        self._guard_ready(require_thread=self._thread_id is not None)
        if not host_inputs:
            return
        for name, arr in host_inputs.items():
            if name not in self._constant_input_names:
                raise KeyError(f"输入 {name!r} 未在 constant_input_names 中声明。")
            shape, dtype = self._input_specs[name]
            if not isinstance(arr, np.ndarray) or arr.dtype != dtype or tuple(arr.shape) != shape:
                raise ValueError(f"常驻输入 {name} 必须为 ({shape}, {dtype}) 的 np.ndarray。")

        self._stream.activate()
        need_sync = False
        try:
            for name, arr in host_inputs.items():
                pinned = self._host_inputs[name]
                if name in self._constant_uploaded and np.array_equal(arr, pinned.array):
                    continue
                np.copyto(pinned.array, arr)
                dst_ptr = int(self._device_inputs[name].data_ptr())  # type: ignore[attr-defined]
                self._stream.copy_h2d_async(dst_ptr, pinned.data_ptr, pinned.nbytes)
                self.h2d_upload_counts[name] += 1
                self._constant_uploaded.add(name)
                need_sync = True
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        if need_sync:
            self._synchronize_or_poison()

    def update_fixed_slot_buffers(self, host_or_device_tensors: dict[str, np.ndarray | int]) -> None:
        """原地覆写已绑定的 Fixed-Slot GPU ``OrtValue``，保持 ``data_ptr()`` 恒定免重捕 CUDA Graph。

        Args:
            host_or_device_tensors: 槽位名到主机 ``np.ndarray`` 或设备指针整数的映射。
        """
        self._guard_ready(require_thread=False)
        for name in host_or_device_tensors:
            if name not in self._fixed_slot_buffers:
                raise KeyError(f"未知 Fixed-Slot 槽位：{name!r}")

        self._stream.activate()
        need_sync = False
        try:
            for name, payload in host_or_device_tensors.items():
                shape, dtype = self._fixed_slot_specs[name]
                device_val = self._fixed_slot_buffers[name]
                dst_ptr = int(device_val.data_ptr())  # type: ignore[attr-defined]
                pinned = self._host_fixed_slots.get(name)
                if isinstance(payload, np.ndarray):
                    if payload.dtype != dtype or tuple(payload.shape) != shape:
                        raise ValueError(
                            f"Fixed-Slot {name} 规格不匹配：预期 ({shape}, {dtype})，实际 ({payload.shape}, {payload.dtype})。"
                        )
                    if pinned is not None:
                        np.copyto(pinned.array, payload)
                        self._stream.copy_h2d_async(dst_ptr, pinned.data_ptr, pinned.nbytes)
                        need_sync = True
                    else:
                        device_val.update_inplace(np.ascontiguousarray(payload))  # type: ignore[attr-defined]
                elif isinstance(payload, int) and not isinstance(payload, bool):
                    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
                    self._stream.copy_d2d_async(dst_ptr, payload, nbytes)
                else:
                    raise TypeError(f"Fixed-Slot {name} 仅支持 np.ndarray 或设备指针 int。")
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        if need_sync:
            self._synchronize_or_poison()

    def _upload_step_inputs(self, host_inputs: dict[str, np.ndarray]) -> None:
        """将当前步输入写入锁页缓冲并异步 H2D；已上传且未变化的常驻输入跳过重复拷贝。"""
        for name, arr in host_inputs.items():
            pinned = self._host_inputs[name]
            if name in self._constant_input_names and name in self._constant_uploaded and np.array_equal(arr, pinned.array):
                continue
            np.copyto(pinned.array, arr)
            dst_ptr = int(self._device_inputs[name].data_ptr())  # type: ignore[attr-defined]
            self._stream.copy_h2d_async(dst_ptr, pinned.data_ptr, pinned.nbytes)
            self.h2d_upload_counts[name] += 1
            if name in self._constant_input_names:
                self._constant_uploaded.add(name)

    def step(
        self,
        host_inputs: dict[str, np.ndarray],
        *,
        copy_outputs_to_host: Sequence[str] = (),
    ) -> dict[str, object]:
        """推进一帧：重放固定形状 CUDA Graph（有状态交替 0/1，无状态单图 0）并按需异步 D2H。

        已通过 ``update_constant_inputs`` 上传的常驻输入可在本方法省略，也可继续传入（值未变时自动跳过 H2D）。

        Args:
            host_inputs: 本步输入名到 ``np.ndarray`` 的映射。
            copy_outputs_to_host: 需要取回主机副本的输出张量名列表。

        Returns:
            输出名到独立主机 ``np.ndarray``（指定取回者）或显存 ``OrtValue`` 的映射。
        """
        self._guard_ready(require_thread=True, require_initialized=True)
        unknown_inputs = set(host_inputs.keys()) - set(self._input_specs.keys())
        missing_inputs = set(self._input_specs.keys()) - set(host_inputs.keys()) - self._constant_uploaded
        if unknown_inputs or missing_inputs:
            raise ValueError(
                f"step 必须提供全部必需输入张量：缺少 {sorted(missing_inputs)}，多余 {sorted(unknown_inputs)}。"
            )
        for name, arr in host_inputs.items():
            shape, dtype = self._input_specs[name]
            if not isinstance(arr, np.ndarray) or arr.dtype != dtype or tuple(arr.shape) != shape:
                raise ValueError(f"输入 {name} 必须为 ({shape}, {dtype}) 的 np.ndarray。")
        for out_name in copy_outputs_to_host:
            if out_name not in self._output_specs:
                raise KeyError(f"请求拷贝未知输出张量：{out_name!r}")

        self._stream.activate()
        try:
            self._upload_step_inputs(host_inputs)
            use_slot_1 = self._binding_1 is not None and self._active_slot == 1
            binding = self._binding_1 if use_slot_1 else self._binding_0
            run_opts = self._run_options_1 if use_slot_1 else self._run_options_0
            self.session.run_with_iobinding(binding, run_opts)  # type: ignore[attr-defined]

            for out_name in copy_outputs_to_host:
                pinned_out = self._host_outputs[out_name]
                src_ptr = int(self._device_outputs[out_name].data_ptr())  # type: ignore[attr-defined]
                self._stream.copy_d2h_async(pinned_out.data_ptr, src_ptr, pinned_out.nbytes)
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        self._synchronize_or_poison()

        if self._state_specs:
            self._active_slot ^= 1
        host_set = set(copy_outputs_to_host)
        return {
            name: (self._host_outputs[name].array.copy() if name in host_set else self._device_outputs[name])
            for name in self._output_specs
        }

    def run(
        self,
        feeds: dict[str, object],
        *,
        keep_outputs_on_device: bool = False,
        run_options: object | None = None,
    ) -> dict[str, object]:
        """兼容静态快路径、动态形状 IO Binding（``gpu_graph_id=-1``）与外部 ``RunOptions`` 前向。

        无状态模式且输入形状精确命中静态规格时自动走 ``step()`` CUDA Graph 快路径；
        变长批输入在同一会话上以 ``gpu_graph_id="-1"`` 经独立非阻塞 ``CudaStream`` 走 IO Binding 执行，
        不干扰预捕获的 ``gpu_graph_id="0"``；传入外部 ``run_options``（如 ``ort.LoraAdapter``）时
        懒创建共享同流的非图 ``OrtGraphRunner`` 执行。

        Args:
            feeds: 输入名到 ``np.ndarray`` 或显存 ``OrtValue`` 的映射。
            keep_outputs_on_device: 为 True 时输出保留在显存 ``OrtValue``，否则拷贝回主机数组。
            run_options: 可选外部 ``ort.RunOptions``（如挂载 ``ort.LoraAdapter``）。

        Returns:
            输出名到 ``np.ndarray`` 或显存 ``OrtValue`` 的字典。
        """
        self._guard_ready(require_thread=self._thread_id is not None)
        if run_options is not None:
            return self._run_with_external_options(
                feeds,
                keep_outputs_on_device=keep_outputs_on_device,
                run_options=run_options,
            )

        # 无状态模式命中静态形状且要求主机输出时直接走 CUDA Graph 快路径。
        if not self._state_specs and not keep_outputs_on_device and self._matches_static_inputs(feeds):
            return self.step(feeds, copy_outputs_to_host=self.output_names)  # type: ignore[arg-type]

        self._stream.activate()
        binding = self.session.io_binding()  # type: ignore[attr-defined]
        # 保活非连续视图转出的临时连续主机数组，防止异步 IO Binding 期间成为悬垂指针。
        kept_cpu_arrays: list[np.ndarray] = []
        output_device = "cuda" if keep_outputs_on_device else "cpu"
        output_device_id = self.device_id if keep_outputs_on_device else 0
        out_names = (
            tuple(str(item.name) for item in self._outputs_meta)  # type: ignore[attr-defined]
            if self._outputs_meta
            else self.output_names
        )

        try:
            try:
                for name, value in feeds.items():
                    if isinstance(value, np.ndarray):
                        contiguous = np.ascontiguousarray(value)
                        kept_cpu_arrays.append(contiguous)
                        binding.bind_cpu_input(name, contiguous)
                    else:
                        binding.bind_ortvalue_input(name, value)
                for name in out_names:
                    binding.bind_output(name, output_device, output_device_id)
                self.session.run_with_iobinding(binding, self._dynamic_run_options)  # type: ignore[attr-defined]
            except BaseException as error:
                self._drain_after_failure(error)
                raise

            try:
                self._stream.synchronize()
                binding.synchronize_outputs()
            except BaseException:
                self._initialized = False
                self._constant_uploaded.clear()
                self._failed = True
                raise
        finally:
            # 无论正常结束还是故障排空，都必须在流同步之后再释放临时连续主机数组，避免悬垂 DMA 读。
            kept_cpu_arrays.clear()

        values = binding.get_outputs() if keep_outputs_on_device else binding.copy_outputs_to_cpu()
        return dict(zip(out_names, values, strict=True))

    def _run_with_external_options(
        self,
        feeds: dict[str, object],
        *,
        keep_outputs_on_device: bool,
        run_options: object,
    ) -> dict[str, object]:
        """懒建同流非图 ``OrtGraphRunner`` 以承载挂载 ``ort.LoraAdapter`` 等外部 ``RunOptions``。"""
        if self._fallback_runner is None:
            non_graph_cfg = replace(
                self._base_config,
                backend="cuda",
                device_id=self.device_id,
                enable_cuda_graph=False,
                cuda_stream_ptr=self._stream.address,
            )
            self._fallback_runner = OrtGraphRunner(self._model_path, non_graph_cfg, stream=self._stream)
        return self._fallback_runner.run(
            feeds,
            keep_outputs_on_device=keep_outputs_on_device,
            run_options=run_options,
        )

    def _matches_static_inputs(self, feeds: dict[str, object]) -> bool:
        """判断动态传入的 feeds 是否与预捕获 CUDA Graph 的静态规格完全一致。"""
        if set(feeds.keys()) != set(self._input_specs.keys()):
            return False
        for name, (shape, dtype) in self._input_specs.items():
            val = feeds[name]
            if not isinstance(val, np.ndarray) or val.dtype != dtype or tuple(val.shape) != shape:
                return False
        return True

    def snapshot_states(self) -> dict[str, np.ndarray]:
        """将当前活跃槽位的全部循环状态异步拉回主机副本（仅用于 make_prompt 预热提取）。"""
        self._guard_ready(require_thread=True, require_initialized=True)
        active_bank = self._state_slot_a if self._active_slot == 0 else self._state_slot_b
        self._stream.activate()
        try:
            for spec in self._state_specs:
                pinned = self._host_states[spec.input_name]
                src_ptr = int(active_bank[spec.input_name].data_ptr())  # type: ignore[attr-defined]
                self._stream.copy_d2h_async(pinned.data_ptr, src_ptr, pinned.nbytes)
        except BaseException as error:
            self._drain_after_failure(error)
            raise
        self._synchronize_or_poison()
        return {spec.input_name: self._host_states[spec.input_name].array.copy() for spec in self._state_specs}

    def _drain_after_failure(self, error: BaseException) -> None:
        """入队或执行失败后尝试排空流，防止在途传输污染下一次请求的锁页缓冲。"""
        # 有状态模式必须强制重置状态槽；无状态模式清掉常驻标记后可安全重传。
        self._initialized = not bool(self._state_specs)
        self._constant_uploaded.clear()
        try:
            self._stream.synchronize()
        except BaseException as cleanup_error:
            self._initialized = False
            self._failed = True
            error.add_note(f"CUDA 图故障后排空流失败，执行器已禁止复用：{cleanup_error}")

    def close(self) -> None:
        """严格逆序释放绑定、会话与设备缓冲（不关闭外部传入的 CudaStream），允许幂等调用。"""
        if self._closed:
            return
        self._closed = True
        if self._stream is not None and not self._failed:
            try:
                self._stream.synchronize()
            except Exception:
                pass
        if self._fallback_runner is not None:
            self._fallback_runner.close()
            self._fallback_runner = None
        self._binding_0 = None
        self._binding_1 = None
        self._run_options_0 = None
        self._run_options_1 = None
        self._dynamic_run_options = None
        # 接口元数据持有原生会话引用，必须先于会话释放。
        self._inputs_meta = []
        self._outputs_meta = []
        self.session = None
        self._device_inputs.clear()
        self._device_outputs.clear()
        self._state_slot_a.clear()
        self._state_slot_b.clear()
        self._fixed_slot_buffers.clear()
        self._host_inputs.clear()
        self._host_outputs.clear()
        self._host_states.clear()
        self._host_fixed_slots.clear()
        self._constant_uploaded.clear()
        self._initialized = False
        self._thread_id = None


__all__ = [
    "OrtGraphRunner",
    "StateTensorSpec",
    "StatefulCudaGraphRunner",
]
