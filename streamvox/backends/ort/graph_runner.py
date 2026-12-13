"""通用 ONNX 图执行器与固定形状双图 Ping-Pong CUDA Graph 有状态流式执行器。"""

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
    """固定形状有状态流式图的双图 Ping-Pong CUDA Graph 执行器。

    使用 ``gpu_graph_id=0``（槽位 A → 槽位 B）与 ``gpu_graph_id=1``（槽位 B → 槽位 A）
    交替重放，彻底消除每帧多状态 D2D 回拷、帧 0 主机零填充和跨流整卡同步。
    """

    def __init__(
        self,
        model_path: Path,
        config: OrtSessionConfig,
        *,
        stream: CudaStream,
        input_specs: dict[str, tuple[tuple[int, ...], np.dtype | type]],
        output_specs: dict[str, tuple[tuple[int, ...], np.dtype | type]],
        state_specs: Sequence[StateTensorSpec],
        fixed_slot_lora_specs: dict[str, tuple[tuple[int, ...], np.dtype | type]] | None = None,
    ) -> None:
        self._stream = stream
        self.device_id = int(stream.device_id)
        self._input_specs = {
            name: (tuple(int(d) for d in shape), np.dtype(dtype)) for name, (shape, dtype) in input_specs.items()
        }
        self._output_specs = {
            name: (tuple(int(d) for d in shape), np.dtype(dtype)) for name, (shape, dtype) in output_specs.items()
        }
        self._state_specs = tuple(state_specs)
        self._fixed_slot_specs = {
            name: (tuple(int(d) for d in shape), np.dtype(dtype))
            for name, (shape, dtype) in (fixed_slot_lora_specs or {}).items()
        }

        self.session: object | None = None
        self._inputs_meta: list[object] = []
        self._outputs_meta: list[object] = []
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
        self._active_slot = 0
        self._thread_id: int | None = None
        self._warmed_up = False
        self._initialized = False
        self._failed = False
        self._closed = False

        try:
            import onnxruntime as ort

            graph_config = replace(
                config,
                backend="cuda",
                device_id=self.device_id,
                enable_cuda_graph=True,
                cuda_stream_ptr=stream.address,
                disable_cpu_fallback=True,
            )
            self.session = OrtSessionFactory.create(model_path, graph_config)
            self._inputs_meta = list(self.session.get_inputs())  # type: ignore[attr-defined]
            self._outputs_meta = list(self.session.get_outputs())  # type: ignore[attr-defined]
            self.providers = tuple(str(p) for p in self.session.get_providers())  # type: ignore[attr-defined]

            for name, (shape, dtype) in self._input_specs.items():
                self._device_inputs[name] = ort.OrtValue.ortvalue_from_shape_and_type(
                    list(shape), dtype.type, "cuda", self.device_id
                )
                self._host_inputs[name] = stream.allocate_host(shape, dtype)

            for name, (shape, dtype) in self._output_specs.items():
                self._device_outputs[name] = ort.OrtValue.ortvalue_from_shape_and_type(
                    list(shape), dtype.type, "cuda", self.device_id
                )
                self._host_outputs[name] = stream.allocate_host(shape, dtype)

            for spec in self._state_specs:
                self._state_slot_a[spec.input_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                    list(spec.shape), spec.dtype.type, "cuda", self.device_id
                )
                self._state_slot_b[spec.input_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                    list(spec.shape), spec.dtype.type, "cuda", self.device_id
                )
                self._host_states[spec.input_name] = stream.allocate_host(spec.shape, spec.dtype)

            for name, (shape, dtype) in self._fixed_slot_specs.items():
                self._fixed_slot_buffers[name] = ort.OrtValue.ortvalue_from_shape_and_type(
                    list(shape), dtype.type, "cuda", self.device_id
                )
                self._host_fixed_slots[name] = stream.allocate_host(shape, dtype)

            # 预建两套固定显存地址绑定实现无拷贝乒乓重放，避免每帧 24~48 次 D2D 回拷。
            self._binding_0 = self._create_binding(self._state_slot_a, self._state_slot_b)
            self._binding_1 = self._create_binding(self._state_slot_b, self._state_slot_a)

            self._run_options_0 = self._create_graph_run_options(ort, "0")
            self._run_options_1 = self._create_graph_run_options(ort, "1")
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(f"StatefulCudaGraphRunner 初始化失败后的清理发生异常：{cleanup_error}")
            raise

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
        if self._closed:
            raise RuntimeError("StatefulCudaGraphRunner 已经关闭。")
        if self._failed:
            raise RuntimeError("StatefulCudaGraphRunner 曾发生流同步失败，禁止复用残留缓冲。")
        if require_thread and self._thread_id != get_ident():
            raise RuntimeError("StatefulCudaGraphRunner 必须在完成预热的同一持久工作线程上执行。")
        if require_initialized and not self._initialized:
            raise RuntimeError("StatefulCudaGraphRunner 尚未初始化状态，请先调用 reset_states_zero 或 load_initial_states。")

    def _zero_device_map(self, buffers: dict[str, object], host_mirror: dict[str, PinnedBuffer]) -> None:
        """通过纯 GPU cudaMemsetAsync 异步清零指定显存字典。"""
        for name, device_val in buffers.items():
            nbytes = host_mirror[name].nbytes
            if nbytes > 0:
                self._stream.memset_async(int(device_val.data_ptr()), 0, nbytes)  # type: ignore[attr-defined]

    def warmup(self) -> None:
        """在持久工作线程上预捕获双图（graph 0 与 graph 1），消除首帧捕获抖动。"""
        self._guard_ready(require_thread=False)
        if self._thread_id is not None and self._thread_id != get_ident():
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
            # 先后捕获 graph 0 (A->B) 与 graph 1 (B->A)，正式请求首帧即可直接重放。
            self.session.run_with_iobinding(self._binding_0, self._run_options_0)  # type: ignore[attr-defined]
            self.session.run_with_iobinding(self._binding_1, self._run_options_1)  # type: ignore[attr-defined]
            self._stream.synchronize()
        except BaseException:
            self._thread_id = None
            self._initialized = False
            raise

        self._active_slot = 0
        self._initialized = False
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
            self._stream.synchronize()
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        self._active_slot = 0
        self._initialized = True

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
            if need_sync:
                self._stream.synchronize()
        except BaseException as error:
            self._drain_after_failure(error)
            raise

    def step(
        self,
        host_inputs: dict[str, np.ndarray],
        *,
        copy_outputs_to_host: Sequence[str] = (),
    ) -> dict[str, object]:
        """推进一帧：交替重放 graph 0/1，仅对指定输出异步 D2H 并返回单次独立副本。

        Args:
            host_inputs: 本步全部非状态输入的名称到 ``np.ndarray`` 映射。
            copy_outputs_to_host: 需要取回主机副本的输出张量名列表。

        Returns:
            输出名到独立主机 ``np.ndarray``（指定取回者）或显存 ``OrtValue`` 的映射。
        """
        self._guard_ready(require_thread=True, require_initialized=True)
        if set(host_inputs.keys()) != set(self._input_specs.keys()):
            raise ValueError("step 必须提供全部已声明输入张量。")
        for out_name in copy_outputs_to_host:
            if out_name not in self._output_specs:
                raise KeyError(f"请求拷贝未知输出张量：{out_name!r}")

        self._stream.activate()
        try:
            for name, (shape, dtype) in self._input_specs.items():
                arr = host_inputs[name]
                if not isinstance(arr, np.ndarray) or arr.dtype != dtype or tuple(arr.shape) != shape:
                    raise ValueError(f"输入 {name} 必须为 ({shape}, {dtype}) 的 np.ndarray。")
                pinned = self._host_inputs[name]
                np.copyto(pinned.array, arr)
                dst_ptr = int(self._device_inputs[name].data_ptr())  # type: ignore[attr-defined]
                self._stream.copy_h2d_async(dst_ptr, pinned.data_ptr, pinned.nbytes)

            if self._active_slot == 0:
                binding, run_opts = self._binding_0, self._run_options_0
            else:
                binding, run_opts = self._binding_1, self._run_options_1
            self.session.run_with_iobinding(binding, run_opts)  # type: ignore[attr-defined]

            for out_name in copy_outputs_to_host:
                pinned_out = self._host_outputs[out_name]
                src_ptr = int(self._device_outputs[out_name].data_ptr())  # type: ignore[attr-defined]
                self._stream.copy_d2h_async(pinned_out.data_ptr, src_ptr, pinned_out.nbytes)
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        try:
            self._stream.synchronize()
        except BaseException:
            # 同步失败无法确认设备是否仍在写锁页缓冲，必须置故障位阻断后续复用。
            self._initialized = False
            self._failed = True
            raise

        self._active_slot ^= 1
        host_set = set(copy_outputs_to_host)
        return {
            name: (self._host_outputs[name].array.copy() if name in host_set else self._device_outputs[name])
            for name in self._output_specs
        }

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
            self._stream.synchronize()
        except BaseException as error:
            self._drain_after_failure(error)
            raise
        return {spec.input_name: self._host_states[spec.input_name].array.copy() for spec in self._state_specs}

    def _drain_after_failure(self, error: BaseException) -> None:
        """入队或执行失败后尝试排空流，防止在途传输污染下一次请求的锁页缓冲。"""
        self._initialized = False
        try:
            self._stream.synchronize()
        except BaseException as cleanup_error:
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
        self._binding_0 = None
        self._binding_1 = None
        self._run_options_0 = None
        self._run_options_1 = None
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
        self._initialized = False
        self._thread_id = None


__all__ = [
    "OrtGraphRunner",
    "StateTensorSpec",
    "StatefulCudaGraphRunner",
]
