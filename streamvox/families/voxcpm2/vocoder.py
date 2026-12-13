"""VoxCPM2 48kHz AudioVAE 有状态流式声码器与 CUDA Graph 固定显存执行器。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from threading import get_ident
from typing import Any, Sequence

import numpy as np

from streamvox_runtime import ensure_single_onnxruntime_distribution, initialize_nvidia_runtime

from ...backends.cuda import CudaStream, PinnedBuffer
from ...backends.ort.graph_runner import OrtGraphRunner, StateTensorSpec
from ...backends.ort.session import OrtSessionConfig, OrtSessionFactory


@dataclass(frozen=True, slots=True)
class AudioVAEStateMetadata:
    """描述 ``audio_vae_metadata.json`` 中单个流式卷积缓存状态规格。"""

    name: str
    module_name: str
    module_type: str
    channels: int
    state_size: int
    stride: int
    trim: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AudioVAEStateMetadata:
        """从 JSON 字典恢复单个状态张量规格。

        Args:
            payload: ``decoder_stateful.state_specs`` 中的单个条目字典。

        Returns:
            解析后的 ``AudioVAEStateMetadata`` 对象。
        """
        return cls(
            name=str(payload["name"]),
            module_name=str(payload["module_name"]),
            module_type=str(payload["module_type"]),
            channels=int(payload["channels"]),
            state_size=int(payload["state_size"]),
            stride=int(payload["stride"]),
            trim=int(payload["trim"]),
        )


def load_audio_vae_state_metadata(metadata_path: str | Path) -> tuple[AudioVAEStateMetadata, ...]:
    """从 ``audio_vae_metadata.json`` 读取全部 26 个流式卷积状态规格。

    Args:
        metadata_path: 导出元数据 JSON 文件路径。

    Returns:
        按图输入顺序排列的 ``AudioVAEStateMetadata`` 元组。
    """
    payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    raw_specs = payload["decoder_stateful"]["state_specs"]
    return tuple(AudioVAEStateMetadata.from_dict(item) for item in raw_specs)


def create_cuda_graph_ort_session(model_path: Path, config: OrtSessionConfig) -> Any:
    """创建支持静态形状 CUDA Graph 的 ORT 会话并强校验主后端不发生回退。

    VoxCPM2 导出的 ``locdit_estimator.onnx``、``locenc.onnx`` 与
    ``audio_vae_decoder_stateful_fp16.onnx`` 含有少量 CPU 形状辅助节点（如 ``Shape``/``Slice``），
    在固定输入形状下 ORT 1.21.1 可安全捕获并 100% 比特等价重放 CUDA Graph；
    当 ``config.disable_cpu_fallback=False`` 时不设置 ``session.disable_cpu_ep_fallback``，
    但仍通过 ``OrtSessionFactory.verify_session_provider`` 严防整会话回退到 CPU EP。

    Args:
        model_path: 目标 ONNX 文件路径。
        config: ORT 会话配置。

    Returns:
        已完成主后端校验的 ``onnxruntime.InferenceSession`` 实例。
    """
    if config.backend != "cuda" or not config.enable_cuda_graph or config.disable_cpu_fallback:
        return OrtSessionFactory.create(model_path, config)

    ensure_single_onnxruntime_distribution()
    initialize_nvidia_runtime(consumer="onnx_cuda", required=True)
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

    cuda_options: dict[str, object] = {
        "device_id": int(config.device_id),
        "arena_extend_strategy": config.arena_extend_strategy,
        "cudnn_conv_algo_search": config.cudnn_conv_algo_search,
        "cudnn_conv_use_max_workspace": "1" if config.cudnn_conv_use_max_workspace else "0",
        "use_tf32": "1" if config.use_tf32 else "0",
        "enable_cuda_graph": "1",
    }
    if config.cuda_stream_ptr is not None:
        cuda_options["user_compute_stream"] = str(int(config.cuda_stream_ptr))

    providers: list[object] = [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
    session = ort.InferenceSession(str(Path(model_path)), sess_options=options, providers=providers)
    OrtSessionFactory.verify_session_provider(session, providers)
    return session


class CudaStaticGraphRunner:
    """支持无状态单图与有状态双图 Ping-Pong 的固定显存 CUDA Graph 执行器。

    核心能力：
    1. 有状态模式（如 AudioVAE 26 状态）：双图 ``gpu_graph_id=0/1`` 显存乒乓，零 647KB CPU/GPU 往返，
       支持 ``cudaMemsetAsync`` 零主机开销重置；
    2. 无状态模式（如 LocDiT 9 步 Euler、LocEnc 单 patch 回灌）：固定 GPU ``OrtValue`` 绑定，
       对声明在 ``constant_input_names`` 中的输入（``mu/cond/dt``）在同 patch 内仅执行一次 H2D；
    3. 兼容 ``fixed_slot_lora_specs`` 原地显存覆写与 ``run(..., run_options=...)`` 动态回退。

    Args:
        model_path: 目标 ONNX 模型路径。
        config: 基础 ORT 会话配置。
        stream: 绑定的独立非阻塞 ``CudaStream``。
        input_specs: 非状态输入名到 ``(shape, dtype)`` 的映射。
        output_specs: 非状态输出名到 ``(shape, dtype)`` 的映射。
        state_specs: 可选循环状态规格序列；为空时运行单图无状态模式。
        fixed_slot_lora_specs: 可选 Fixed-Slot LoRA 槽位规格映射。
        constant_input_names: 同一推理轮次内通常不变的输入名集合（变化时才执行 H2D）。
        enforce_single_thread: 为 True 时强制要求预热与执行处于同一持久线程（声码器线程）。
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
        enforce_single_thread: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self._base_config = config
        self._stream = stream
        self.device_id = int(stream.device_id)
        self._enforce_single_thread = bool(enforce_single_thread)
        self._input_specs = {
            name: (tuple(int(dim) for dim in shape), np.dtype(dtype))
            for name, (shape, dtype) in input_specs.items()
        }
        self._output_specs = {
            name: (tuple(int(dim) for dim in shape), np.dtype(dtype))
            for name, (shape, dtype) in output_specs.items()
        }
        self._fixed_slot_specs = {
            name: (tuple(int(dim) for dim in shape), np.dtype(dtype))
            for name, (shape, dtype) in (fixed_slot_lora_specs or {}).items()
        }
        self._constant_input_names = frozenset(constant_input_names)
        self._constant_uploaded: set[str] = set()
        self.h2d_upload_counts: dict[str, int] = {name: 0 for name in self._input_specs}

        self.session: Any | None = None
        self._fallback_runner: OrtGraphRunner | None = None
        self._inputs_meta: list[Any] = []
        self._outputs_meta: list[Any] = []
        self._state_specs: tuple[StateTensorSpec, ...] = ()
        self._device_inputs: dict[str, Any] = {}
        self._device_outputs: dict[str, Any] = {}
        self._state_slot_a: dict[str, Any] = {}
        self._state_slot_b: dict[str, Any] = {}
        self._fixed_slot_buffers: dict[str, Any] = {}
        self._host_inputs: dict[str, PinnedBuffer] = {}
        self._host_outputs: dict[str, PinnedBuffer] = {}
        self._host_states: dict[str, PinnedBuffer] = {}
        self._host_fixed_slots: dict[str, PinnedBuffer] = {}
        self._binding_0: Any | None = None
        self._binding_1: Any | None = None
        self._run_options_0: Any | None = None
        self._run_options_1: Any | None = None
        self._dynamic_run_options: Any | None = None
        self._active_slot = 0
        self._thread_id: int | None = None
        self._warmed_up = False
        self._initialized = False
        self._failed = False
        self._closed = False
        self.providers: tuple[str, ...] = ()
        self.input_names: tuple[str, ...] = ()
        self.output_names: tuple[str, ...] = ()

        try:
            self._initialize_cuda_resources(state_specs)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(f"CudaStaticGraphRunner 初始化失败后的清理发生异常：{cleanup_error}")
            raise

    @property
    def fixed_slot_specs(self) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
        """返回只读 Fixed-Slot 槽位规格映射（兼容 ``OrtLoraManager.apply_fixed_slots``）。"""
        return dict(self._fixed_slot_specs)

    def _initialize_cuda_resources(self, state_specs: Sequence[StateTensorSpec]) -> None:
        """创建 CUDA Graph 会话并一次性分配全部固定地址 GPU/锁页缓冲。"""
        import onnxruntime as ort

        graph_config = replace(
            self._base_config,
            backend="cuda",
            device_id=self.device_id,
            enable_cuda_graph=True,
            cuda_stream_ptr=self._stream.address,
            disable_cpu_fallback=False,
        )
        self.session = create_cuda_graph_ort_session(self.model_path, graph_config)
        self._inputs_meta = list(self.session.get_inputs())
        self._outputs_meta = list(self.session.get_outputs())
        self.providers = tuple(str(item) for item in self.session.get_providers())
        self.input_names = tuple(item.name for item in self._inputs_meta)
        self.output_names = tuple(self._output_specs.keys())

        # 按会话真实输出表对齐状态输出名，防止导出命名差异导致绑定错位。
        actual_out_names = [item.name for item in self._outputs_meta]
        resolved_states: list[StateTensorSpec] = []
        state_offset = len(self._output_specs)
        for idx, spec in enumerate(state_specs):
            out_name = spec.output_name if spec.output_name else actual_out_names[state_offset + idx]
            resolved_states.append(StateTensorSpec(spec.input_name, out_name, spec.shape, spec.dtype))
        self._state_specs = tuple(resolved_states)

        self._allocate_buffers(ort)
        self._binding_0 = self._create_binding(self._state_slot_a, self._state_slot_b)
        self._run_options_0 = self._build_graph_run_options(ort, "0")
        if self._state_specs:
            self._binding_1 = self._create_binding(self._state_slot_b, self._state_slot_a)
            self._run_options_1 = self._build_graph_run_options(ort, "1")
        else:
            # 无状态单图模型无需前置状态初始化即可直接执行。
            self._initialized = True
        self._dynamic_run_options = ort.RunOptions()
        self._dynamic_run_options.add_run_config_entry("gpu_graph_id", "-1")

    def _allocate_buffers(self, ort: Any) -> None:
        """预分配全部固定设备地址 ``OrtValue`` 与托管锁页主机缓冲。"""
        for name, (shape, dtype) in self._input_specs.items():
            self._device_inputs[name] = ort.OrtValue.ortvalue_from_shape_and_type(
                list(shape), dtype.type, "cuda", self.device_id
            )
            self._host_inputs[name] = self._stream.allocate_host(shape, dtype)

        for name, (shape, dtype) in self._output_specs.items():
            self._device_outputs[name] = ort.OrtValue.ortvalue_from_shape_and_type(
                list(shape), dtype.type, "cuda", self.device_id
            )
            self._host_outputs[name] = self._stream.allocate_host(shape, dtype)

        for spec in self._state_specs:
            self._state_slot_a[spec.input_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                list(spec.shape), spec.dtype.type, "cuda", self.device_id
            )
            self._state_slot_b[spec.input_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                list(spec.shape), spec.dtype.type, "cuda", self.device_id
            )
            self._host_states[spec.input_name] = self._stream.allocate_host(spec.shape, spec.dtype)

        for name, (shape, dtype) in self._fixed_slot_specs.items():
            self._fixed_slot_buffers[name] = ort.OrtValue.ortvalue_from_shape_and_type(
                list(shape), dtype.type, "cuda", self.device_id
            )
            self._host_fixed_slots[name] = self._stream.allocate_host(shape, dtype)

    def _create_binding(self, in_states: dict[str, Any], out_states: dict[str, Any]) -> Any:
        """构造固定显存地址 ``IoBinding``，供 CUDA Graph 零重绑重放。"""
        binding = self.session.io_binding()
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
    def _build_graph_run_options(ort: Any, graph_id: str) -> Any:
        """构造指定 ``gpu_graph_id`` 且禁用整卡同步的 ``RunOptions``。"""
        opts = ort.RunOptions()
        opts.add_run_config_entry("gpu_graph_id", graph_id)
        opts.add_run_config_entry("disable_synchronize_execution_providers", "1")
        return opts

    def _guard_ready(self, *, require_thread: bool = False, require_initialized: bool = False) -> None:
        """统一校验关闭、故障、线程亲和性与状态初始化前置条件。"""
        if self._closed or self.session is None:
            raise RuntimeError("CudaStaticGraphRunner 已经关闭。")
        if self._failed:
            raise RuntimeError("CudaStaticGraphRunner 曾发生流同步故障，禁止继续复用。")
        if require_thread and self._enforce_single_thread and self._thread_id != get_ident():
            raise RuntimeError("CudaStaticGraphRunner 必须在完成预热的同一持久工作线程上执行。")
        if require_initialized and not self._initialized:
            raise RuntimeError("CudaStaticGraphRunner 尚未初始化状态，请先调用 reset_states_zero 或 load_initial_states。")

    def _zero_device_map(self, buffers: dict[str, Any], host_mirror: dict[str, PinnedBuffer]) -> None:
        """通过纯 GPU ``cudaMemsetAsync`` 异步清零指定显存槽位。"""
        for name, device_val in buffers.items():
            nbytes = host_mirror[name].nbytes
            if nbytes > 0:
                self._stream.memset_async(int(device_val.data_ptr()), 0, nbytes)

    def warmup(self) -> None:
        """预捕获全部静态 CUDA Graph（无状态捕单图，有状态捕双图 0/1），消除首包捕获抖动。"""
        self._guard_ready(require_thread=False)
        if self._enforce_single_thread and self._thread_id is not None and self._thread_id != get_ident():
            raise RuntimeError("CudaStaticGraphRunner 预热与执行必须使用同一持久线程。")
        if self._warmed_up:
            return

        self._thread_id = get_ident()
        self._stream.activate()
        try:
            self._zero_device_map(self._device_inputs, self._host_inputs)
            self._zero_device_map(self._state_slot_a, self._host_states)
            self._zero_device_map(self._state_slot_b, self._host_states)
            self._zero_device_map(self._fixed_slot_buffers, self._host_fixed_slots)
            self.session.run_with_iobinding(self._binding_0, self._run_options_0)
            if self._binding_1 is not None:
                self.session.run_with_iobinding(self._binding_1, self._run_options_1)
            self._stream.synchronize()
        except BaseException:
            self._thread_id = None
            raise

        self._constant_uploaded.clear()
        self._active_slot = 0
        self._initialized = not bool(self._state_specs)
        self._warmed_up = True

    def reset_states_zero(self) -> None:
        """在 GPU 端通过 ``cudaMemsetAsync`` 零拷贝清零状态槽位 A。"""
        self._guard_ready(require_thread=self._thread_id is not None)
        self._stream.activate()
        self._zero_device_map(self._state_slot_a, self._host_states)
        self._active_slot = 0
        self._initialized = True

    def load_initial_states(self, host_states: dict[str, np.ndarray]) -> None:
        """通过锁页缓冲将主机预热状态异步载入槽位 A。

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
                arr = np.asarray(host_states[spec.input_name], dtype=spec.dtype)
                if tuple(arr.shape) != spec.shape:
                    raise ValueError(f"状态 {spec.input_name} 形状不匹配：预期 {spec.shape}，实际 {arr.shape}。")
                pinned = self._host_states[spec.input_name]
                np.copyto(pinned.array, arr)
                self._stream.copy_h2d_async(int(self._state_slot_a[spec.input_name].data_ptr()), pinned.data_ptr, pinned.nbytes)
            self._stream.synchronize()
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        self._active_slot = 0
        self._initialized = True

    def update_fixed_slot_buffers(self, host_or_device_tensors: dict[str, np.ndarray | int]) -> None:
        """原地覆写 Fixed-Slot GPU ``OrtValue``，保持设备地址恒定免重捕 CUDA Graph。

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
                dst_ptr = int(self._fixed_slot_buffers[name].data_ptr())
                if isinstance(payload, np.ndarray):
                    if payload.dtype != dtype or tuple(payload.shape) != shape:
                        raise ValueError(f"Fixed-Slot {name} 规格不匹配：预期 ({shape}, {dtype})，实际 ({payload.shape}, {payload.dtype})。")
                    pinned = self._host_fixed_slots[name]
                    np.copyto(pinned.array, payload)
                    self._stream.copy_h2d_async(dst_ptr, pinned.data_ptr, pinned.nbytes)
                    need_sync = True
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

    def _upload_step_inputs(self, host_inputs: dict[str, np.ndarray]) -> None:
        """将当前步输入写入锁页缓冲并异步 H2D；对未变化的常驻输入跳过重复拷贝。"""
        for name, (shape, dtype) in self._input_specs.items():
            arr = host_inputs[name]
            if not isinstance(arr, np.ndarray) or arr.dtype != dtype or tuple(arr.shape) != shape:
                raise ValueError(f"输入 {name} 必须为 ({shape}, {dtype}) 的 np.ndarray。")
            pinned = self._host_inputs[name]
            if name in self._constant_input_names and name in self._constant_uploaded and np.array_equal(arr, pinned.array):
                continue
            np.copyto(pinned.array, arr)
            dst_ptr = int(self._device_inputs[name].data_ptr())
            self._stream.copy_h2d_async(dst_ptr, pinned.data_ptr, pinned.nbytes)
            self.h2d_upload_counts[name] += 1
            if name in self._constant_input_names:
                self._constant_uploaded.add(name)

    def step(
        self,
        host_inputs: dict[str, np.ndarray],
        *,
        copy_outputs_to_host: Sequence[str] = (),
    ) -> dict[str, Any]:
        """重放固定形状 CUDA Graph 并仅将指定输出异步 D2H 回传主机。

        Args:
            host_inputs: 本步全部非状态输入名到 ``np.ndarray`` 的映射。
            copy_outputs_to_host: 需要取回主机副本的输出名列表。

        Returns:
            输出名到独立主机数组（指定取回者）或设备 ``OrtValue`` 的映射。
        """
        self._guard_ready(require_thread=True, require_initialized=True)
        if set(host_inputs.keys()) != set(self._input_specs.keys()):
            raise ValueError("step 必须提供全部已声明输入张量。")
        for out_name in copy_outputs_to_host:
            if out_name not in self._output_specs:
                raise KeyError(f"请求拷贝未知输出张量：{out_name!r}")

        self._stream.activate()
        try:
            self._upload_step_inputs(host_inputs)
            use_slot_1 = bool(self._binding_1 is not None and self._active_slot == 1)
            binding = self._binding_1 if use_slot_1 else self._binding_0
            run_opts = self._run_options_1 if use_slot_1 else self._run_options_0
            self.session.run_with_iobinding(binding, run_opts)
            for out_name in copy_outputs_to_host:
                pinned_out = self._host_outputs[out_name]
                src_ptr = int(self._device_outputs[out_name].data_ptr())
                self._stream.copy_d2h_async(pinned_out.data_ptr, src_ptr, pinned_out.nbytes)
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        try:
            self._stream.synchronize()
        except BaseException:
            self._initialized = False
            self._failed = True
            raise

        if self._state_specs:
            self._active_slot ^= 1
        host_set = set(copy_outputs_to_host)
        return {
            name: (self._host_outputs[name].array.copy() if name in host_set else self._device_outputs[name])
            for name in self._output_specs
        }

    def run(
        self,
        feeds: dict[str, Any],
        *,
        keep_outputs_on_device: bool = False,
        run_options: Any | None = None,
    ) -> dict[str, Any]:
        """兼容动态形状（``gpu_graph_id=-1``）与 ``ort.LoraAdapter``（非图回退会话）前向。

        Args:
            feeds: 输入名到数组的映射。
            keep_outputs_on_device: 是否保留输出在显存（仅非图回退会话使用）。
            run_options: 可选外部 ``ort.RunOptions``（如挂载 ``ort.LoraAdapter``）。

        Returns:
            输出名到 ``np.ndarray`` 的映射。
        """
        self._guard_ready(require_thread=False)
        if run_options is not None:
            if self._fallback_runner is None:
                non_graph_cfg = replace(
                    self._base_config,
                    backend="cuda",
                    device_id=self.device_id,
                    enable_cuda_graph=False,
                    cuda_stream_ptr=self._stream.address,
                )
                self._fallback_runner = OrtGraphRunner(self.model_path, non_graph_cfg, stream=self._stream)
            return self._fallback_runner.run(
                feeds,
                keep_outputs_on_device=keep_outputs_on_device,
                run_options=run_options,
            )

        # 命中静态形状且无状态约束时直接走 CUDA Graph 快路径。
        if not self._state_specs and self._matches_static_inputs(feeds):
            return self.step(feeds, copy_outputs_to_host=self.output_names)

        # 变长输入（如 create_voice 编码多 patch）在同一会话上用 gpu_graph_id=-1 绕过图捕获。
        self._stream.activate()
        host_feeds = {name: np.ascontiguousarray(val) for name, val in feeds.items()}
        outputs = self.session.run(None, host_feeds, run_options=self._dynamic_run_options)
        out_names = [item.name for item in self._outputs_meta]
        return dict(zip(out_names, outputs, strict=True))

    def _matches_static_inputs(self, feeds: dict[str, Any]) -> bool:
        """判断动态传入的 feeds 是否与预捕获 CUDA Graph 的静态形状完全一致。"""
        if set(feeds.keys()) != set(self._input_specs.keys()):
            return False
        for name, (shape, dtype) in self._input_specs.items():
            val = feeds[name]
            if not isinstance(val, np.ndarray) or val.dtype != dtype or tuple(val.shape) != shape:
                return False
        return True

    def snapshot_states(self) -> dict[str, np.ndarray]:
        """将当前活跃状态槽异步拷贝回主机副本（仅用于预热快照）。"""
        self._guard_ready(require_thread=True, require_initialized=True)
        active_bank = self._state_slot_a if self._active_slot == 0 else self._state_slot_b
        self._stream.activate()
        try:
            for spec in self._state_specs:
                pinned = self._host_states[spec.input_name]
                src_ptr = int(active_bank[spec.input_name].data_ptr())
                self._stream.copy_d2h_async(pinned.data_ptr, src_ptr, pinned.nbytes)
            self._stream.synchronize()
        except BaseException as error:
            self._drain_after_failure(error)
            raise
        return {spec.input_name: self._host_states[spec.input_name].array.copy() for spec in self._state_specs}

    def _drain_after_failure(self, error: BaseException) -> None:
        """异常后排空流，防止在途 DMA 污染后续请求锁页缓冲。"""
        self._initialized = False
        self._constant_uploaded.clear()
        try:
            self._stream.synchronize()
        except BaseException as cleanup_error:
            self._failed = True
            error.add_note(f"CUDA 图故障后排空流失败：{cleanup_error}")

    def close(self) -> None:
        """按严格逆序释放绑定、会话与显存缓冲（不销毁外部传入的 CudaStream），允许幂等调用。"""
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


class AudioVAEStreamingVocoder:
    """实现 ``StreamingVocoderStage`` 协议的同进程 48kHz AudioVAE 有状态流式声码器。

    核心架构：
    - 彻底废弃旧版 ``multiprocessing(spawn)`` 子进程与 ``self.results`` 内存泄漏；
    - CUDA 后端独占独立 ``CudaStream`` + 双图 Ping-Pong CUDA Graph（26 卷积状态全程驻留显存）；
    - CPU / DirectML 后端走 ``OrtGraphRunner`` 并原地复用 26 状态数组列表。

    Args:
        decoder_onnx_path: ``audio_vae_decoder_stateful_fp16.onnx`` 路径。
        metadata_path: ``audio_vae_metadata.json`` 路径。
        session_config: 声码器专用 ORT 会话配置。
        patch_size: 单 patch 潜变量时间步（默认 4）。
        decode_chunk_size: 每潜变量时间步输出采样点数（默认 1920）。
        latent_dim: 潜变量通道数（默认 64）。
        sample_rate: 输出音频采样率（默认 48000 Hz）。
        stream: CUDA 后端下的独立非阻塞 ``CudaStream``（Stream 1）。
        runner: 可选已构造的底层执行器（用于单元测试依赖注入）。
        state_metadata: 可选预解析状态元数据（用于单元测试）。
    """

    def __init__(
        self,
        *,
        decoder_onnx_path: Path,
        metadata_path: Path,
        session_config: OrtSessionConfig,
        patch_size: int,
        decode_chunk_size: int,
        latent_dim: int,
        sample_rate: int = 48000,
        stream: CudaStream | None = None,
        runner: Any | None = None,
        state_metadata: Sequence[AudioVAEStateMetadata] | None = None,
    ) -> None:
        self.patch_size = int(patch_size)
        self.decode_chunk_size = int(decode_chunk_size)
        self.chunk_samples = int(self.patch_size * self.decode_chunk_size)
        self.latent_dim = int(latent_dim)
        self.sample_rate = int(sample_rate)
        self.state_metadata = (
            tuple(state_metadata) if state_metadata is not None else load_audio_vae_state_metadata(metadata_path)
        )
        self._state_specs = tuple(
            StateTensorSpec(
                input_name=item.name,
                output_name="",
                shape=(1, item.channels, item.state_size),
                dtype=np.float32,
            )
            for item in self.state_metadata
        )
        self._closed = False
        self._cpu_states: dict[str, np.ndarray] = {}
        self._is_cuda_graph_runner = False

        if runner is not None:
            self._runner: Any = runner
            self._is_cuda_graph_runner = hasattr(runner, "step") and hasattr(runner, "reset_states_zero")
            self.providers: tuple[str, ...] = tuple(getattr(runner, "providers", ("FakeExecutionProvider",)))
            return

        if session_config.backend == "cuda":
            if stream is None:
                raise ValueError("CUDA 后端下 AudioVAEStreamingVocoder 必须绑定独立 CudaStream。")
            self._runner = CudaStaticGraphRunner(
                Path(decoder_onnx_path),
                session_config,
                stream=stream,
                input_specs={"latent_patch": ((1, self.patch_size, self.latent_dim), np.float32)},
                output_specs={"waveform_chunk": ((1, 1, self.chunk_samples), np.float32)},
                state_specs=self._state_specs,
                enforce_single_thread=True,
            )
            self._is_cuda_graph_runner = True
            self.providers = self._runner.providers
            return

        self._runner = OrtGraphRunner(Path(decoder_onnx_path), session_config)
        self.providers = self._runner.providers

    def warmup(self) -> None:
        """在唯一持久 Vocoder 线程完成预热与双图 CUDA Graph 捕获。"""
        if self._closed:
            raise RuntimeError("AudioVAEStreamingVocoder 已经关闭。")
        if self._is_cuda_graph_runner:
            self._runner.warmup()
            self._runner.reset_states_zero()
            return
        self.reset(None)
        dummy_patch = np.zeros((1, self.patch_size, self.latent_dim), dtype=np.float32)
        self.decode_chunk(dummy_patch, frame_offset=0, is_final=False)
        self.reset(None)

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        """重置 26 路流式卷积缓存状态（CUDA 走 ``cudaMemsetAsync`` 零主机开销清零）。

        Args:
            initial_state: 可选预热状态映射；为 None 时全部置零。
        """
        if self._closed:
            raise RuntimeError("AudioVAEStreamingVocoder 已经关闭。")
        if self._is_cuda_graph_runner:
            if initial_state is None:
                self._runner.reset_states_zero()
            else:
                self._runner.load_initial_states(initial_state)
            return

        if initial_state is None:
            self._cpu_states = {
                spec.input_name: np.zeros(spec.shape, dtype=np.float32) for spec in self._state_specs
            }
            return
        self._cpu_states = {
            spec.input_name: np.array(initial_state[spec.input_name], dtype=np.float32, copy=True)
            for spec in self._state_specs
        }

    def decode_chunk(
        self,
        codes_or_latent: np.ndarray,
        *,
        frame_offset: int,
        is_final: bool = False,
    ) -> np.ndarray:
        """解码单个或多个连续潜变量 patch 为单声道 48kHz ``float32`` PCM 波形。

        Args:
            codes_or_latent: 形状为 ``[P, D]`` 或 ``[N, P, D]`` 的潜变量 patch 数组。
            frame_offset: 当前块首 patch 序号（满足协议签名，有状态解码依赖内部卷积状态）。
            is_final: 是否为当前段最后一块。

        Returns:
            连续的一维 ``float32`` PCM 音频数组。
        """
        _ = frame_offset, is_final
        if self._closed:
            raise RuntimeError("AudioVAEStreamingVocoder 已经关闭。")

        arr = np.asarray(codes_or_latent, dtype=np.float32)
        if arr.size == 0:
            return np.empty((0,), dtype=np.float32)
        if arr.ndim == 2:
            patches = arr[None, ...]
        elif arr.ndim == 3:
            patches = arr
        else:
            raise ValueError(f"latent patch 必须为 2D 或 3D 数组，实际形状为 {arr.shape}。")

        if patches.shape[1:] != (self.patch_size, self.latent_dim):
            raise ValueError(
                f"预期 patch 维度 ({self.patch_size}, {self.latent_dim})，实际收到 {patches.shape[1:]}。"
            )

        if patches.shape[0] == 1:
            return self._decode_single_patch(patches)
        chunks = [self._decode_single_patch(patches[idx : idx + 1]) for idx in range(int(patches.shape[0]))]
        return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)

    def _decode_single_patch(self, patch_3d: np.ndarray) -> np.ndarray:
        """推进单个 ``[1, P, D]`` patch 并原地更新 26 个流式卷积状态。"""
        contiguous_patch = np.ascontiguousarray(patch_3d, dtype=np.float32)
        if self._is_cuda_graph_runner:
            outputs = self._runner.step({"latent_patch": contiguous_patch}, copy_outputs_to_host=("waveform_chunk",))
            waveform = np.asarray(outputs["waveform_chunk"], dtype=np.float32)
            return np.ascontiguousarray(waveform.reshape(-1), dtype=np.float32)

        if not self._cpu_states and self._state_specs:
            self.reset(None)
        feeds: dict[str, Any] = {"latent_patch": contiguous_patch}
        feeds.update(self._cpu_states)
        outputs = self._runner.run(feeds)
        out_values = list(outputs.values())
        waveform = np.asarray(out_values[0], dtype=np.float32).reshape(-1)
        for spec, next_state in zip(self._state_specs, out_values[1:], strict=True):
            self._cpu_states[spec.input_name] = np.asarray(next_state, dtype=np.float32)
        return np.ascontiguousarray(waveform, dtype=np.float32)

    def snapshot_state(self) -> dict[str, np.ndarray]:
        """导出全部 26 路卷积状态的主机独立副本（仅用于预热快照）。"""
        if self._closed:
            raise RuntimeError("AudioVAEStreamingVocoder 已经关闭。")
        if self._is_cuda_graph_runner:
            return self._runner.snapshot_states()
        return {name: arr.copy() for name, arr in self._cpu_states.items()}

    def close(self) -> None:
        """幂等释放底层声码器推理会话与状态引用。"""
        if self._closed:
            return
        self._closed = True
        self._cpu_states.clear()
        if self._runner is not None:
            self._runner.close()
            self._runner = None


__all__ = [
    "AudioVAEStateMetadata",
    "AudioVAEStreamingVocoder",
    "CudaStaticGraphRunner",
    "create_cuda_graph_ort_session",
    "load_audio_vae_state_metadata",
]
