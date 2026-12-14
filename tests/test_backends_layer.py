"""Layer 1 统一后端层单元测试与原生 b8683 / ORT 1.21.1 集成验证。"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
from threading import RLock, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gguf
import numpy as np
import onnxruntime as ort
import pytest

from streamvox.backends import (
    AdapterKey,
    BackendStatus,
    CudaEvent,
    CudaRuntime,
    CudaStream,
    DeviceBufferView,
    ExecutionTarget,
    GGML_TYPE_F32,
    GgufAdapterPool,
    LlamaContext,
    LlamaContextConfig,
    LlamaModel,
    LlamaSampler,
    NativeLibrary,
    OrtGraphRunner,
    OrtLoraManager,
    OrtLoraMode,
    OrtSessionConfig,
    OrtSessionFactory,
    PrecisionPolicy,
    ReusableBatch,
    StateTensorSpec,
    StatefulCudaGraphRunner,
    build_execution_plan,
    detect_cpu_topology,
    load_native_core,
    native_library,
    parse_device_spec,
    resolve_cpu_thread_plan,
    select_llama_backend,
    select_onnx_backend,
)
from streamvox.backends import device as device_mod
from streamvox_runtime import native_loader


def _find_llama_bin_dir() -> Path | None:
    """定位本机可用的 llama.cpp b8683 原生库目录（兼容主仓与共享工作树）。"""
    candidates = [
        Path(__file__).resolve().parents[1] / "streamvox" / "bin",
        Path(r"g:\Workspace\projects\streamvox-code\streamvox\bin"),
    ]
    env_dir = os.getenv("STREAMVOX_NATIVE_BIN_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    for directory in candidates:
        if any((directory / name).is_file() for name in ("llama.dll", "libllama.so", "libllama.dylib")):
            return directory
    return None


def _build_tiny_llama_gguf(path: Path) -> dict[str, np.ndarray]:
    """构建无量化的微型 2 层 Llama FP32 GGUF 模型用于原生解码与数值对照。"""
    rng = np.random.default_rng(83)
    weights: dict[str, np.ndarray] = {
        "token_embd.weight": rng.normal(0, 0.3, (9, 8)).astype(np.float32),
        "output.weight": rng.normal(0, 0.3, (9, 8)).astype(np.float32),
        "output_norm.weight": np.ones(8, dtype=np.float32),
    }
    for layer in range(2):
        for name, shape in (
            ("attn_q", (8, 8)),
            ("attn_k", (4, 8)),
            ("attn_v", (4, 8)),
            ("attn_output", (8, 8)),
            ("ffn_gate", (16, 8)),
            ("ffn_up", (16, 8)),
            ("ffn_down", (8, 16)),
        ):
            weights[f"blk.{layer}.{name}.weight"] = rng.normal(0, 0.2, shape).astype(np.float32)
        for name in ("attn_norm", "ffn_norm"):
            weights[f"blk.{layer}.{name}.weight"] = np.ones(8, dtype=np.float32)

    writer = gguf.GGUFWriter(path, "llama")
    writer.add_name("Layer1 Tiny Llama")
    writer.add_tokenizer_model("none")
    writer.add_vocab_size(9)
    writer.add_context_length(1024)
    writer.add_embedding_length(8)
    writer.add_block_count(2)
    writer.add_feed_forward_length(16)
    writer.add_head_count(2)
    writer.add_head_count_kv(1)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(4)
    writer.add_rope_freq_base(500000.0)
    writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    for name, value in weights.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return weights


def _build_tiny_lora_gguf(path: Path, *, seed: int = 7) -> None:
    """构建符合 llama.cpp b8683 规范的微型 GGUF LoRA 适配器。"""
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", 8.0)
    # GGUF 张量维度按 (ne1, ne0) 传入 numpy，lora_a 形状 [rank=2, in=8]，lora_b 形状 [out=8, rank=2]。
    writer.add_tensor("blk.0.attn_q.weight.lora_a", rng.normal(0, 0.4, (2, 8)).astype(np.float32))
    writer.add_tensor("blk.0.attn_q.weight.lora_b", rng.normal(0, 0.4, (8, 2)).astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _numpy_llama_reference(weights: dict[str, np.ndarray], embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """独立 NumPy 参考实现：相邻 RoPE、GQA 与 SwiGLU 前馈。"""
    batch, length, _ = embeddings.shape
    state = embeddings.copy()
    mask = np.triu(np.full((length, length), -np.inf, dtype=np.float32), 1)
    theta = np.arange(length, dtype=np.float32)[:, None] / (500000.0 ** (np.arange(0, 4, 2, dtype=np.float32) / 4))
    cosine, sine = np.cos(theta)[None, :, None], np.sin(theta)[None, :, None]
    for layer in range(2):
        prefix = f"blk.{layer}."
        norm = state / np.sqrt(np.mean(state * state, axis=-1, keepdims=True) + 1e-5)
        query = (norm @ weights[prefix + "attn_q.weight"].T).reshape(batch, length, 2, 4)
        key = (norm @ weights[prefix + "attn_k.weight"].T).reshape(batch, length, 1, 4)
        value = (norm @ weights[prefix + "attn_v.weight"].T).reshape(batch, length, 1, 4)
        for proj in (query, key):
            even, odd = proj[..., ::2].copy(), proj[..., 1::2].copy()
            proj[..., ::2] = even * cosine - odd * sine
            proj[..., 1::2] = even * sine + odd * cosine
        query, key, value = (item.transpose(0, 2, 1, 3) for item in (query, key, value))
        scores = (query @ key.transpose(0, 1, 3, 2)) * 0.5 + mask
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        attn = (probs @ value).transpose(0, 2, 1, 3).reshape(batch, length, 8)
        state += attn @ weights[prefix + "attn_output.weight"].T
        norm = state / np.sqrt(np.mean(state * state, axis=-1, keepdims=True) + 1e-5)
        gate = norm @ weights[prefix + "ffn_gate.weight"].T
        act = gate / (1.0 + np.exp(-gate))
        state += (act * (norm @ weights[prefix + "ffn_up.weight"].T)) @ weights[prefix + "ffn_down.weight"].T
    state = state / np.sqrt(np.mean(state * state, axis=-1, keepdims=True) + 1e-5)
    final = state[:, -1]
    return final, final @ weights["output.weight"].T


def _encode_varint(value: int) -> bytes:
    """最小标准库 protobuf varint 编码，用于无第三方依赖生成测试 ONNX 图。"""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _pb_bytes(field_no: int, payload: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(payload)) + payload


def _pb_int(field_no: int, value: int) -> bytes:
    return _encode_varint((field_no << 3) | 0) + _encode_varint(value)


def _pb_value_info(name: str, dims: list[int], elem_type: int = 1) -> bytes:
    shape = b"".join(_pb_bytes(1, _pb_int(1, dim)) for dim in dims)
    tensor_type = _pb_int(1, elem_type) + _pb_bytes(2, shape)
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_bytes(1, name.encode("utf-8")) + _pb_bytes(2, type_proto)


def _write_minimal_add_onnx(path: Path) -> None:
    """零依赖写出一个最小合法 ``y = x + bias`` FP32 ONNX 图（opset 17）。"""
    node = (
        _pb_bytes(1, b"x")
        + _pb_bytes(1, b"bias")
        + _pb_bytes(2, b"y")
        + _pb_bytes(4, b"Add")
    )
    bias_raw = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).tobytes()
    init = (
        _pb_int(1, 4)
        + _pb_int(2, 1)  # FLOAT
        + _pb_bytes(8, b"bias")
        + _pb_bytes(9, bias_raw)
    )
    graph = (
        _pb_bytes(1, node)
        + _pb_bytes(2, b"tiny_add")
        + _pb_bytes(5, init)
        + _pb_bytes(11, _pb_value_info("x", [1, 4]))
        + _pb_bytes(12, _pb_value_info("y", [1, 4]))
    )
    opset = _pb_int(2, 17)
    model = _pb_int(1, 8) + _pb_bytes(7, graph) + _pb_bytes(8, opset)
    path.write_bytes(model)


# ---------------------------------------------------------------------------
# 1. device.py & native_loader.py 测试
# ---------------------------------------------------------------------------


def test_parse_device_spec_and_build_execution_plan() -> None:
    """验证设备解析与跨家族显式后端计划构建。"""
    assert parse_device_spec("auto").mode == "auto"
    assert parse_device_spec("CPU").mode == "cpu"
    assert parse_device_spec("gpu").device_index == 0
    assert parse_device_spec("GPU:2").device_index == 2

    with pytest.raises(TypeError):
        parse_device_spec(123)  # type: ignore[arg-type]
    for bad in ("", "gpu:", "gpu:-1", "gpu:abc", "cuda"):
        with pytest.raises(ValueError):
            parse_device_spec(bad)

    plan = build_execution_plan(
        "gpu:1",
        families=("llama", "onnx"),
        llama_backend="cpu",
        onnx_provider="directml",
        precision="native_bf16",
    )
    assert plan.precision == PrecisionPolicy.NATIVE_BF16
    assert plan.get("llama") == ExecutionTarget("llama", "cpu", None, "cpu")
    assert plan.get("onnx") == ExecutionTarget("onnx", "gpu", 1, "directml")


def test_select_llama_backend_strict_no_silent_fallback() -> None:
    """显式 llama GPU 请求与 gpu 模式不可用时必须报错，禁止静默降级。"""
    # ONNX 用 GPU 时允许 llama 单独选 CPU。
    res_cpu = select_llama_backend(
        target=ExecutionTarget("llama", "gpu", 0, "cpu"),
        model_label="test",
        packaged_backends=("cuda", "vulkan"),
    )
    assert res_cpu.backend == "cpu"

    # 显式请求未打包后端 -> 报错。
    with pytest.raises(RuntimeError, match="未打包"):
        select_llama_backend(
            target=ExecutionTarget("llama", "gpu", 0, "vulkan"),
            model_label="test",
            packaged_backends=("cuda",),
            availability_checker=lambda _: True,
        )

    # 显式请求不可用后端（strict_explicit=True）-> 报错拒绝回退。
    with pytest.raises(RuntimeError, match="拒绝回退"):
        select_llama_backend(
            target=ExecutionTarget("llama", "gpu", 0, "cuda"),
            model_label="test",
            strict_explicit=True,
            packaged_backends=("cuda", "vulkan"),
            availability_checker=lambda b: b == "vulkan",
        )

    # strict_explicit=False 允许告警后回退。
    res_fallback = select_llama_backend(
        target=ExecutionTarget("llama", "gpu", 0, "cuda"),
        model_label="test",
        strict_explicit=False,
        packaged_backends=("cuda", "vulkan"),
        availability_checker=lambda b: b == "vulkan",
    )
    assert res_fallback.backend == "vulkan"

    # auto 模式按优先级选首个可用打包后端。
    res_auto = select_llama_backend(
        target=ExecutionTarget("llama", "auto", 1, None),
        model_label="test",
        packaged_backends=("cuda", "vulkan"),
        availability_checker=lambda b: b == "vulkan",
    )
    assert res_auto.backend == "vulkan" and res_auto.gpu_index == 1


def test_select_onnx_backend_and_tensorrt_nvinfer_guard() -> None:
    """显式 DirectML 不受 CUDA 覆盖，TensorRT 缺 nvinfer_10 时拒绝静默回退。"""
    res_dml = select_onnx_backend(
        target=ExecutionTarget("onnx", "gpu", 2, "directml"),
        model_label="test",
        available_providers=("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"),
    )
    assert res_dml.backend == "dml" and res_dml.device_index == 2

    with pytest.raises(RuntimeError, match="不可用"):
        select_onnx_backend(
            target=ExecutionTarget("onnx", "gpu", 0, "directml"),
            model_label="test",
            available_providers=("CPUExecutionProvider",),
        )

    with patch.object(device_mod, "_is_tensorrt_library_loadable", return_value=False):
        with pytest.raises(RuntimeError, match="nvinfer_10"):
            select_onnx_backend(
                target=ExecutionTarget("onnx", "gpu", 0, "tensorrt"),
                model_label="test",
                available_providers=("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"),
            )


def test_cpu_topology_and_thread_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 CPU 性能核拓扑探测与 GPU/CPU 线程规划。"""
    device_mod._clear_cpu_topology_cache()
    topo = detect_cpu_topology()
    assert 1 <= topo.performance_cores <= topo.physical_cores_per_socket <= topo.physical_cores <= topo.logical_cpus

    monkeypatch.delenv("STREAMVOX_LLAMA_CPU_THREADS", raising=False)
    monkeypatch.delenv("STREAMVOX_LLAMA_CPU_THREADS_BATCH", raising=False)
    cpu_plan = resolve_cpu_thread_plan(is_gpu=False)
    assert cpu_plan.n_threads == topo.performance_cores
    assert cpu_plan.n_threads_batch == cpu_plan.n_threads

    gpu_plan = resolve_cpu_thread_plan(is_gpu=True)
    assert 1 <= gpu_plan.n_threads <= 4

    monkeypatch.setenv("STREAMVOX_LLAMA_CPU_THREADS", "3")
    env_plan = resolve_cpu_thread_plan(is_gpu=False)
    assert env_plan.n_threads == 3 and env_plan.source == "env"


def test_backend_status_public_dict_is_static() -> None:
    """BackendStatus 静态快照将 dml 归一化为 directml 并直接输出全部会话。"""
    status = BackendStatus(
        llama_backend="cuda",
        llama_device_id=0,
        onnx_backend="dml",
        onnx_device_id=0,
        onnx_sessions={"vocoder": ("DmlExecutionProvider", "CPUExecutionProvider")},
    )
    assert status.to_public_dict() == {
        "llama": "cuda",
        "onnx": "directml",
        "onnx_sessions": {"vocoder": ["DmlExecutionProvider", "CPUExecutionProvider"]},
    }


def test_native_loader_single_ort_check_is_cached_and_patch_safe() -> None:
    """单 ORT 发行包检查缓存命中时不再重复查 metadata，且 patch 时自动重新生效。"""
    native_loader._clear_onnxruntime_check_cache()
    real_version = native_loader.importlib.metadata.version
    call_count = 0

    def spy_version(pkg: str) -> str:
        nonlocal call_count
        call_count += 1
        return real_version(pkg)

    with patch.object(native_loader.importlib.metadata, "version", side_effect=spy_version):
        native_loader.ensure_single_onnxruntime_distribution()
        first_calls = call_count
        native_loader.ensure_single_onnxruntime_distribution()
        assert call_count == first_calls  # 缓存命中，不再扫描
        native_loader._clear_onnxruntime_check_cache()
        native_loader.ensure_single_onnxruntime_distribution()
        assert call_count == first_calls * 2

    # 即使刚才缓存已填充，patch 为冲突版本也必须立即重新检测并报错。
    with patch.object(native_loader.importlib.metadata, "version", return_value="1.21.1"):
        with pytest.raises(RuntimeError, match="多个 ONNX Runtime"):
            native_loader.ensure_single_onnxruntime_distribution()


# ---------------------------------------------------------------------------
# 2. llama 后端单元测试与真实 b8683 集成测试
# ---------------------------------------------------------------------------


def test_native_library_selects_highest_scoring_cpu_isa(tmp_path: Path) -> None:
    """CPU 后端选择必须按 ggml_backend_score() 选最高分微架构，绝不硬编码 x64。"""
    for name in ("ggml-cpu-x64.dll", "ggml-cpu-haswell.dll", "ggml-cpu-alderlake.dll"):
        (tmp_path / name).write_bytes(b"fake")
    scores = {"ggml-cpu-x64.dll": 10, "ggml-cpu-haswell.dll": 50, "ggml-cpu-alderlake.dll": 90}

    lib = NativeLibrary.__new__(NativeLibrary)
    lib.directory = tmp_path
    lib._suffix = ".dll"
    lib._handles = []

    def fake_cdll(path_str: str) -> object:
        name = Path(path_str).name
        return SimpleNamespace(ggml_backend_score=lambda: scores[name])

    with patch.object(ct, "CDLL", side_effect=fake_cdll):
        chosen = lib._select_best_cpu_library("ggml-cpu")
    assert chosen.name == "ggml-cpu-alderlake.dll"


def test_native_library_device_rejects_missing_device_without_fallback() -> None:
    """指定 llama 后端设备数为 0 时必须直接报错，禁止退回 CPU。"""
    lib = NativeLibrary.__new__(NativeLibrary)
    lib._lock = RLock()
    lib._load_backend = Mock(return_value=11)
    lib.ggml_backend_reg_dev_count = Mock(return_value=0)
    lib.ggml_backend_reg_dev_get = Mock()
    with pytest.raises(RuntimeError, match="vulkan.*可用设备数为 0"):
        lib.device("vulkan", 0)
    lib.ggml_backend_reg_dev_get.assert_not_called()


def test_llama_context_exact_logits_mask_and_idempotent_adapters() -> None:
    """验证精确 logits_indices（消除 prefill 全量计算 Bug）、clear_memory 默认策略与复数 LoRA 幂等性。"""
    captured_masks: list[np.ndarray] = []
    set_adapters_calls: list[tuple[int, int]] = []
    clear_calls: list[bool] = []

    fake_logits = np.arange(10, dtype=np.float32)
    fake_emb = np.arange(4, dtype=np.float32)

    class FakeApi:
        def llama_set_embeddings(self, _ctx: int, _flag: bool) -> None:
            pass

        def llama_decode(self, _ctx: int, batch: object) -> int:
            n = int(batch.n_tokens)  # type: ignore[attr-defined]
            mask = np.ctypeslib.as_array(batch.logits, shape=(n,)).copy()  # type: ignore[attr-defined]
            captured_masks.append(mask)
            return 0

        def llama_get_logits_ith(self, _ctx: int, _idx: int) -> ct.POINTER(ct.c_float):
            return fake_logits.ctypes.data_as(ct.POINTER(ct.c_float))

        def llama_get_embeddings_ith(self, _ctx: int, _idx: int) -> ct.POINTER(ct.c_float):
            return fake_emb.ctypes.data_as(ct.POINTER(ct.c_float))

        def llama_get_memory(self, _ctx: int) -> int:
            return 99

        def llama_memory_clear(self, _mem: int, data: bool) -> None:
            clear_calls.append(bool(data))

        def llama_set_adapters_lora(self, _ctx: int, _ptrs: object, count: int, _scales: object) -> int:
            set_adapters_calls.append((_ctx, int(count)))
            return 0

        def llama_batch_init(self, n_tokens: int, embd_dim: int, n_seq_max: int) -> object:
            # 用纯 ctypes 内存块模拟原生批次结构，不依赖真实 DLL。
            tok_buf = (ct.c_int32 * n_tokens)() if embd_dim == 0 else None
            emb_buf = (ct.c_float * (n_tokens * embd_dim))() if embd_dim > 0 else None
            pos_buf = (ct.c_int32 * n_tokens)()
            nseq_buf = (ct.c_int32 * n_tokens)()
            seq_flat = (ct.c_int32 * (n_tokens * n_seq_max))()
            seq_ptrs = (ct.POINTER(ct.c_int32) * n_tokens)()
            for idx in range(n_tokens):
                seq_ptrs[idx] = ct.cast(ct.addressof(seq_flat) + idx * n_seq_max * 4, ct.POINTER(ct.c_int32))
            log_buf = (ct.c_int8 * n_tokens)()
            batch = SimpleNamespace(
                n_tokens=0,
                token=ct.cast(tok_buf, ct.POINTER(ct.c_int32)) if tok_buf is not None else None,
                embd=ct.cast(emb_buf, ct.POINTER(ct.c_float)) if emb_buf is not None else None,
                pos=ct.cast(pos_buf, ct.POINTER(ct.c_int32)),
                n_seq_id=ct.cast(nseq_buf, ct.POINTER(ct.c_int32)),
                seq_id=seq_ptrs,
                logits=ct.cast(log_buf, ct.POINTER(ct.c_int8)),
                _keepalive=(tok_buf, emb_buf, pos_buf, nseq_buf, seq_flat, seq_ptrs, log_buf),
            )
            return batch

        def llama_batch_free(self, _batch: object) -> None:
            pass

    ctx = LlamaContext.__new__(LlamaContext)
    ctx._api = FakeApi()  # type: ignore[assignment]
    ctx._lock = RLock()
    ctx._closed = False
    ctx.handle = 1234
    ctx._batch_limit = 64
    ctx._extract_hidden = False
    ctx._batches = {}
    ctx._active_adapters = ()
    ctx._active_adapters_sig = ()
    ctx.config = LlamaContextConfig(n_ctx=64, n_batch=64, n_ubatch=64, n_seq_max=2, embeddings=True)
    ctx.model = SimpleNamespace(n_embd_inp=4, n_embd_out=4, vocab_size=10, is_recurrent=False)  # type: ignore[assignment]

    # 6 个 token 预填充且同时请求 embeddings，仅最后一个位置 logits_mask 应为 1。
    logits, hidden = ctx.decode_embeddings(
        np.zeros((6, 4), dtype=np.float32),
        np.arange(6, dtype=np.int32),
        np.zeros(6, dtype=np.int32),
        logits_indices=(5,),
        extract_logits=True,
        extract_embeddings=True,
        logit_slice=(2, 4),
    )
    assert np.array_equal(captured_masks[0], np.array([0, 0, 0, 0, 0, 1], dtype=np.int8))
    assert logits is not None and logits.shape == (1, 4)
    assert np.array_equal(logits[0], np.array([2, 3, 4, 5], dtype=np.float32))
    assert hidden is not None and hidden.shape == (1, 4)

    # 非循环模型默认 clear_data=False；循环模型默认 clear_data=True。
    ctx.clear_memory()
    ctx.model.is_recurrent = True  # type: ignore[misc]
    ctx.clear_memory()
    assert clear_calls == [False, True]

    # 幂等 LoRA 挂载：相同 (handle, scale) 第二次调用不触发原生 API。
    fake_adapter = SimpleNamespace(handle=777, key=AdapterKey("backbone", "alice", "abc"))
    ctx.set_adapters([(fake_adapter, 0.8)])  # type: ignore[list-item]
    ctx.set_adapters([(fake_adapter, 0.8)])  # type: ignore[list-item]
    ctx.clear_adapters()
    assert set_adapters_calls == [(1234, 1), (1234, 0)]


def test_llama_context_vocab1_keeps_steady_embeddings_without_toggle() -> None:
    """验证 vocab_size==1 离线拆头模型保持 embeddings 常开且不逐帧切换破坏 CUDA Graph。"""
    captured_masks: list[np.ndarray] = []
    set_emb_calls: list[bool] = []
    fake_emb = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    class FakeApi:
        def llama_set_embeddings(self, _ctx: int, flag: bool) -> None:
            set_emb_calls.append(bool(flag))

        def llama_decode(self, _ctx: int, batch: object) -> int:
            n = int(batch.n_tokens)  # type: ignore[attr-defined]
            captured_masks.append(np.ctypeslib.as_array(batch.logits, shape=(n,)).copy())  # type: ignore[attr-defined]
            return 0

        def llama_get_embeddings_ith(self, _ctx: int, idx: int) -> ct.POINTER(ct.c_float):
            arr = fake_emb + float(idx)
            self._keep = arr
            return arr.ctypes.data_as(ct.POINTER(ct.c_float))

        def llama_batch_init(self, n_tokens: int, embd_dim: int, n_seq_max: int) -> object:
            emb_buf = (ct.c_float * (n_tokens * embd_dim))()
            pos_buf = (ct.c_int32 * n_tokens)()
            nseq_buf = (ct.c_int32 * n_tokens)()
            seq_flat = (ct.c_int32 * (n_tokens * n_seq_max))()
            seq_ptrs = (ct.POINTER(ct.c_int32) * n_tokens)()
            for idx in range(n_tokens):
                seq_ptrs[idx] = ct.cast(ct.addressof(seq_flat) + idx * n_seq_max * 4, ct.POINTER(ct.c_int32))
            log_buf = (ct.c_int8 * n_tokens)()
            return SimpleNamespace(
                n_tokens=0,
                token=None,
                embd=ct.cast(emb_buf, ct.POINTER(ct.c_float)),
                pos=ct.cast(pos_buf, ct.POINTER(ct.c_int32)),
                n_seq_id=ct.cast(nseq_buf, ct.POINTER(ct.c_int32)),
                seq_id=seq_ptrs,
                logits=ct.cast(log_buf, ct.POINTER(ct.c_int8)),
                _keepalive=(emb_buf, pos_buf, nseq_buf, seq_flat, seq_ptrs, log_buf),
            )

        def llama_batch_free(self, _batch: object) -> None:
            pass

    ctx = LlamaContext.__new__(LlamaContext)
    ctx._api = FakeApi()  # type: ignore[assignment]
    ctx._lock = RLock()
    ctx._closed = False
    ctx.handle = 5678
    ctx._batch_limit = 32
    ctx._extract_hidden = True
    ctx._batches = {}
    ctx._active_adapters = ()
    ctx._active_adapters_sig = ()
    ctx.config = LlamaContextConfig(n_ctx=32, n_batch=32, n_ubatch=32, n_seq_max=2, embeddings=True)
    ctx.model = SimpleNamespace(n_embd_inp=4, n_embd_out=4, vocab_size=1, is_recurrent=False)  # type: ignore[assignment]

    # 1. prefill 不取输出（Breeze depth 第 0 步）：不调用 llama_set_embeddings(False)，返回值仍为 (None, None)。
    l0, h0 = ctx.decode_embeddings(
        np.zeros((2, 4), dtype=np.float32),
        np.array([0, 0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        logits_indices=(),
        extract_logits=False,
        extract_embeddings=False,
    )
    assert l0 is None and h0 is None

    # 2. 2-token prefill 仅取第 1 位隐态（Qwen3 predictor 拆头）：全置 mask=1 避免 overriding 告警，只抽 idx=1。
    l1, h1 = ctx.decode_embeddings(
        np.zeros((2, 4), dtype=np.float32),
        np.array([0, 1], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        logits_indices=(1,),
        extract_logits=False,
        extract_embeddings=True,
    )
    assert l1 is None and h1 is not None and h1.shape == (1, 4)
    assert np.allclose(h1[0], fake_emb + 1.0)
    assert set_emb_calls == []
    assert all(np.all(mask == 1) for mask in captured_masks)


def test_real_llama_b8683_decode_prefix_state_lora_and_sampler(tmp_path: Path) -> None:
    """使用真实 llama.dll b8683 验证 ISA 选型、精准解码、KV 复用、状态快照、复数 LoRA 与采样器。"""
    bin_dir = _find_llama_bin_dir()
    if bin_dir is None:
        pytest.skip("当前环境未提供 llama.cpp b8683 动态库")

    cwd_before = os.getcwd()
    api = native_library(bin_dir)
    assert os.getcwd() == cwd_before
    # 验证复数 LoRA 与内存/状态符号均已绑定，且无已移除的旧单数符号。
    assert hasattr(api, "llama_set_adapters_lora")
    assert not hasattr(api, "llama_set_adapter_lora")
    assert hasattr(api, "llama_memory_seq_cp")
    assert hasattr(api, "llama_state_seq_get_data")
    assert api.selected_cpu_library is None or api.selected_cpu_library.name != "ggml-cpu-x64.dll"

    model_path = tmp_path / "tiny.gguf"
    lora_path = tmp_path / "tiny.lora.gguf"
    weights = _build_tiny_llama_gguf(model_path)
    _build_tiny_lora_gguf(lora_path, seed=19)

    model = LlamaModel(model_path, backend="cpu", api=api)
    pool = GgufAdapterPool(model, max_bytes=1024 * 1024)
    ctx = model.create_context(
        LlamaContextConfig(
            n_ctx=128,
            n_batch=64,
            n_ubatch=64,
            n_seq_max=2,
            embeddings=True,
            flash_attn=False,
            kv_type=GGML_TYPE_F32,
        )
    )
    sampler = LlamaSampler(greedy=True, api=api)
    try:
        assert model.is_recurrent is False
        rng = np.random.default_rng(18)
        prefix = rng.normal(size=(2, 3, 8)).astype(np.float32)
        pos = np.tile(np.arange(3, dtype=np.int32), (2, 1))
        logits, hidden = ctx.decode_embeddings(
            prefix,
            pos,
            np.array([0, 1], dtype=np.int32),
            extract_logits=True,
            extract_embeddings=True,
        )
        ref_hidden, ref_logits = _numpy_llama_reference(weights, prefix)
        assert logits is not None and hidden is not None
        np.testing.assert_allclose(hidden, ref_hidden, atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(logits, ref_logits, atol=3e-5, rtol=3e-5)

        # 验证原生贪心采样器与 argmax 一致。
        sampled = sampler.sample(ctx, -1)
        assert sampled == int(np.argmax(logits[-1]))

        # 验证 clear_memory(clear_data=False) 比特级一致。
        ctx.clear_memory()
        single_prefix = prefix[0]
        base_logits, _ = ctx.decode_embeddings(
            single_prefix,
            np.arange(3, dtype=np.int32),
            np.zeros(3, dtype=np.int32),
            extract_logits=True,
            extract_embeddings=False,
        )
        assert base_logits is not None
        assert ctx.seq_pos_max(0) == 2

        # 验证 seq_cp + seq_rm 零拷贝前缀扇出与截断。
        ctx.seq_cp(0, 1, 0, 3)
        assert ctx.seq_pos_max(1) == 2
        next_tok = np.array([2, 2], dtype=np.int32)
        step_logits, _ = ctx.decode_tokens(
            next_tok,
            np.array([3, 3], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            logits_indices=(0, 1),
        )
        assert step_logits is not None
        np.testing.assert_allclose(step_logits[0], step_logits[1], atol=1e-6)

        # 验证 export_seq_state / import_seq_state 单序列快照恢复。
        ctx.seq_rm(0, 3, -1)
        snap = ctx.export_seq_state(0)
        assert isinstance(snap, bytearray) and len(snap) > 0
        ctx.clear_memory()
        restored = ctx.import_seq_state(0, snap)
        assert restored == len(snap)
        after_restore, _ = ctx.decode_tokens(
            np.array([2], dtype=np.int32),
            np.array([3], dtype=np.int32),
            np.array([0], dtype=np.int32),
        )
        assert after_restore is not None
        np.testing.assert_allclose(after_restore[0], step_logits[0], atol=1e-6)

        # 验证复数 llama_set_adapters_lora 热切换与零偏移恢复。
        key = AdapterKey(stage_id="backbone", adapter_id="voice_a", sha256="deadbeef")
        lora_handle = pool.get_or_load(key, lora_path)
        assert lora_handle.metadata.get("adapter.type") == "lora"

        ctx.clear_memory()
        ctx.set_adapters([(lora_handle, 1.0)])
        lora_logits, _ = ctx.decode_embeddings(
            single_prefix,
            np.arange(3, dtype=np.int32),
            np.zeros(3, dtype=np.int32),
            extract_logits=True,
        )
        assert lora_logits is not None
        assert float(np.max(np.abs(lora_logits - base_logits))) > 1e-3

        ctx.clear_memory()
        ctx.clear_adapters()
        restored_base, _ = ctx.decode_embeddings(
            single_prefix,
            np.arange(3, dtype=np.int32),
            np.zeros(3, dtype=np.int32),
            extract_logits=True,
        )
        assert restored_base is not None
        np.testing.assert_allclose(restored_base, base_logits, atol=1e-5)
    finally:
        sampler.close()
        ctx.close()
        pool.clear()
        model.close()


# ---------------------------------------------------------------------------
# 3. ORT session / BF16 门禁 / Ping-Pong CUDA Graph / LoRA 测试
# ---------------------------------------------------------------------------


def test_ort_verify_session_provider_and_bf16_variant_gate(tmp_path: Path) -> None:
    """验证 ORT 严禁回退、TensorRT 缺失报错与 BF16 变体仅 CUDA+NATIVE_BF16 启用。"""
    session = Mock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="回退"):
        OrtSessionFactory.verify_session_provider(session, ["DmlExecutionProvider", "CPUExecutionProvider"])
    session.disable_fallback.assert_not_called()

    session.get_providers.return_value = ["CUDAExecutionProvider"]
    OrtSessionFactory.verify_session_provider(session, [("CUDAExecutionProvider", {"device_id": 0})])
    session.disable_fallback.assert_called_once()

    base = tmp_path / "locdit.onnx"
    bf16 = tmp_path / "locdit.cuda_bf16.onnx"
    base.write_bytes(b"fp32")
    bf16.write_bytes(b"bf16")

    assert OrtSessionFactory.select_variant_path(base, backend="cuda", precision=PrecisionPolicy.NATIVE_BF16) == bf16
    assert OrtSessionFactory.select_variant_path(base, backend="cuda", precision=PrecisionPolicy.LOSSLESS) == base
    assert OrtSessionFactory.select_variant_path(base, backend="cpu", precision=PrecisionPolicy.NATIVE_BF16) == base
    assert OrtSessionFactory.select_variant_path(base, backend="dml", precision=PrecisionPolicy.NATIVE_BF16) == base

    with patch("streamvox.backends.ort.session.initialize_nvidia_runtime"), patch(
        "streamvox.backends.ort.session._is_tensorrt_library_loadable", return_value=False
    ):
        with pytest.raises(RuntimeError, match="nvinfer_10.*回退"):
            OrtSessionFactory.create(base, OrtSessionConfig(backend="tensorrt"))


def test_ort_graph_runner_executes_minimal_cpu_onnx(tmp_path: Path) -> None:
    """验证 OrtGraphRunner 真实运行 CPU ONNX 图及幂等释放。"""
    onnx_path = tmp_path / "add.onnx"
    _write_minimal_add_onnx(onnx_path)
    runner = OrtGraphRunner(
        onnx_path,
        OrtSessionConfig(backend="cpu", intra_op_threads=1, deterministic_compute=True),
    )
    try:
        x = np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32)
        out = runner.run({"x": x})
        np.testing.assert_allclose(out["y"], np.array([[11.0, 22.0, 33.0, 44.0]], dtype=np.float32))
    finally:
        runner.close()
        runner.close()
    with pytest.raises(RuntimeError, match="已经关闭"):
        runner.run({"x": np.zeros((1, 4), dtype=np.float32)})


class _FakeCudaStream:
    """纯 CPU 替身流，记录异步清零、复制、事件与同步序列。"""

    def __init__(self) -> None:
        self.device_id = 0
        self.ops: list[tuple[str, object]] = []
        self.sync_count = 0
        self.fail_on_sync = False

    @property
    def address(self) -> int:
        return 0xCAFE

    def activate(self) -> None:
        pass

    def memset_async(self, dst: int, val: int, nbytes: int) -> None:
        self.ops.append(("memset", (dst, val, nbytes)))

    def copy_h2d_async(self, dst: int, src: int, nbytes: int) -> None:
        self.ops.append(("h2d", (dst, src, nbytes)))

    def copy_d2h_async(self, dst: int, src: int, nbytes: int) -> None:
        self.ops.append(("d2h", (dst, src, nbytes)))

    def copy_d2d_async(self, dst: int, src: int, nbytes: int) -> None:
        self.ops.append(("d2d", (dst, src, nbytes)))

    def synchronize(self) -> None:
        self.sync_count += 1
        if self.fail_on_sync:
            raise RuntimeError("sync failed")


def _make_fake_pinned(shape: tuple[int, ...], dtype: np.dtype) -> SimpleNamespace:
    arr = np.zeros(shape, dtype=dtype)
    return SimpleNamespace(shape=shape, dtype=dtype, array=arr, data_ptr=int(arr.ctypes.data), nbytes=int(arr.nbytes))


def test_stateful_cuda_graph_runner_ping_pong_and_fixed_slot_lora() -> None:
    """验证双图 Ping-Pong（零 D2D 回拷）、纯 GPU 帧 0 清零与 Fixed-Slot 秩填充地址不变。"""
    runner = StatefulCudaGraphRunner.__new__(StatefulCudaGraphRunner)
    stream = _FakeCudaStream()
    runner._stream = stream  # type: ignore[assignment]
    runner.device_id = 0
    runner._model_path = Path("fake.onnx")
    runner._base_config = OrtSessionConfig(backend="cuda", device_id=0)
    runner._input_specs = {"x": ((1, 4), np.dtype(np.float32))}
    runner._output_specs = {"audio": ((1, 4), np.dtype(np.float32))}
    runner.output_names = ("audio",)
    runner._constant_input_names = frozenset()
    runner._constant_uploaded = set()
    runner.h2d_upload_counts = {"x": 0}
    runner._state_specs = (StateTensorSpec("st", "next_st", (1, 4), np.dtype(np.float32)),)
    runner._enforce_single_thread = True
    runner._fallback_runner = None
    runner._dynamic_run_options = "OPTS_DYN"
    runner._fixed_slot_specs = {
        "lora_a": ((4, 8), np.dtype(np.float32)),
        "lora_scale": ((1,), np.dtype(np.float32)),
    }
    runner._device_inputs = {"x": SimpleNamespace(data_ptr=lambda: 1001)}
    runner._device_outputs = {"audio": SimpleNamespace(data_ptr=lambda: 2001)}
    runner._state_slot_a = {"st": SimpleNamespace(data_ptr=lambda: 3001)}
    runner._state_slot_b = {"st": SimpleNamespace(data_ptr=lambda: 3002)}
    runner._fixed_slot_buffers = {
        "lora_a": SimpleNamespace(data_ptr=lambda: 4001),
        "lora_scale": SimpleNamespace(data_ptr=lambda: 4002),
    }
    runner._host_inputs = {"x": _make_fake_pinned((1, 4), np.dtype(np.float32))}  # type: ignore[dict-item]
    runner._host_outputs = {"audio": _make_fake_pinned((1, 4), np.dtype(np.float32))}  # type: ignore[dict-item]
    runner._host_states = {"st": _make_fake_pinned((1, 4), np.dtype(np.float32))}  # type: ignore[dict-item]
    runner._host_fixed_slots = {  # type: ignore[dict-item]
        "lora_a": _make_fake_pinned((4, 8), np.dtype(np.float32)),
        "lora_scale": _make_fake_pinned((1,), np.dtype(np.float32)),
    }
    runner._binding_0 = "BIND_0"
    runner._binding_1 = "BIND_1"
    runner._run_options_0 = "OPTS_0"
    runner._run_options_1 = "OPTS_1"
    runner._active_slot = 0
    runner._thread_id = None
    runner._warmed_up = False
    runner._initialized = False
    runner._failed = False
    runner._closed = False
    runner._inputs_meta = []
    runner._outputs_meta = []
    executed: list[tuple[object, object]] = []
    runner.session = SimpleNamespace(run_with_iobinding=lambda b, o: executed.append((b, o)))

    # 1. warmup 应使用 GPU memset 清零并先后捕获 graph 0 与 graph 1。
    runner.warmup()
    assert runner._thread_id == get_ident()
    assert executed == [("BIND_0", "OPTS_0"), ("BIND_1", "OPTS_1")]
    assert any(op == "memset" and args[0] == 3001 for op, args in stream.ops)

    # 2. 帧 0 纯 GPU 清零 + 连续两步 Ping-Pong，无任何 D2D 状态拷贝！
    stream.ops.clear()
    executed.clear()
    runner.reset_states_zero()
    assert stream.ops == [("memset", (3001, 0, 16))]
    runner.step({"x": np.ones((1, 4), dtype=np.float32)}, copy_outputs_to_host=("audio",))
    runner.step({"x": np.ones((1, 4), dtype=np.float32)}, copy_outputs_to_host=("audio",))
    assert executed == [("BIND_0", "OPTS_0"), ("BIND_1", "OPTS_1")]
    assert not any(op == "d2d" for op, _ in stream.ops)

    # 3. Fixed-Slot LoRA 模式 2B：低秩 (2, 8) 零填充到 (4, 8) 且显存地址恒定。
    lora_mgr = OrtLoraManager(mode=OrtLoraMode.FIXED_SLOT)
    small_a = np.ones((2, 8), dtype=np.float32)
    lora_mgr.apply_fixed_slots(runner, {"lora_a": small_a}, scale=0.75)
    assert runner._fixed_slot_buffers["lora_a"].data_ptr() == 4001  # type: ignore[attr-defined]
    assert np.all(runner._host_fixed_slots["lora_a"].array[:2] == 1.0)
    assert np.all(runner._host_fixed_slots["lora_a"].array[2:] == 0.0)
    assert float(runner._host_fixed_slots["lora_scale"].array[0]) == pytest.approx(0.75)

    # 超出最大秩上限必须报错。
    with pytest.raises(ValueError, match="超出预分配最大秩上限"):
        lora_mgr.apply_fixed_slots(runner, {"lora_a": np.ones((5, 8), dtype=np.float32)}, scale=1.0)

    # 卸载 LoRA 时将 scale 置 0。
    lora_mgr.apply_fixed_slots(runner, None, scale=0.0)
    assert float(runner._host_fixed_slots["lora_scale"].array[0]) == 0.0

    # 4. 同步失败后毒化保护，禁止复用。
    stream.fail_on_sync = True
    with pytest.raises(RuntimeError, match="sync failed"):
        runner.step({"x": np.ones((1, 4), dtype=np.float32)})
    assert runner._failed is True
    with pytest.raises(RuntimeError, match="禁止复用"):
        runner.step({"x": np.ones((1, 4), dtype=np.float32)})

    runner.close()
    runner.close()


def test_ort_lora_manager_mode_2a_lru_and_run_options(tmp_path: Path) -> None:
    """验证模式 2A（ort.LoraAdapter + RunOptions.add_active_adapter）加载与 LRU 淘汰。"""
    p1 = tmp_path / "a1.onnx_adapter"
    p2 = tmp_path / "a2.onnx_adapter"
    p1.write_bytes(b"x" * 100)
    p2.write_bytes(b"y" * 100)

    loaded_paths: list[str] = []

    class FakeLoraAdapter:
        def Load(self, path: str) -> None:
            loaded_paths.append(path)

    attached: list[object] = []

    class FakeRunOptions:
        def add_active_adapter(self, adapter: object) -> None:
            attached.append(adapter)

    mgr = OrtLoraManager(mode=OrtLoraMode.ORT_ADAPTER, max_bytes=150)
    k1 = AdapterKey("locdit", "a1", "sha1")
    k2 = AdapterKey("locdit", "a2", "sha2")
    with patch.object(ort, "LoraAdapter", FakeLoraAdapter), patch.object(ort, "RunOptions", FakeRunOptions):
        a1 = mgr.load_ort_adapter(k1, p1)
        assert mgr.load_ort_adapter(k1, p1) is a1
        assert len(loaded_paths) == 1
        a2 = mgr.load_ort_adapter(k2, p2)
        # 超出 max_bytes=150，k1 应被淘汰。
        assert len(mgr) == 1
        opts = mgr.build_run_options([k2])
        assert isinstance(opts, FakeRunOptions) and attached == [a2]
        with pytest.raises(KeyError):
            mgr.build_run_options([k1])
    mgr.clear()
    assert len(mgr) == 0


# ---------------------------------------------------------------------------
# 4. cuda.py 与 tensor_bridge.py 测试
# ---------------------------------------------------------------------------


def test_cuda_stream_and_event_lifecycle_with_mock_runtime() -> None:
    """使用模拟 cudart 句柄验证非阻塞流、同步事件与幂等释放顺序。"""
    events_log: list[str] = []

    class FakeRuntime:
        def set_device(self, dev: int) -> None:
            events_log.append(f"set_dev:{dev}")

        def stream_create_non_blocking(self, dev: int) -> int:
            events_log.append(f"stream_create:{dev}")
            return 101

        def stream_synchronize(self, dev: int, ptr: int) -> None:
            events_log.append(f"stream_sync:{dev}:{ptr}")

        def stream_destroy(self, dev: int, ptr: int) -> None:
            events_log.append(f"stream_destroy:{dev}:{ptr}")

        def event_create_disable_timing(self, dev: int) -> int:
            events_log.append(f"event_create:{dev}")
            return 202

        def event_record(self, ev: int, st: int) -> None:
            events_log.append(f"event_record:{ev}:{st}")

        def stream_wait_event(self, st: int, ev: int) -> None:
            events_log.append(f"stream_wait:{st}:{ev}")

        def event_destroy(self, ev: int) -> None:
            events_log.append(f"event_destroy:{ev}")

        def memset_async(self, dst: int, val: int, nbytes: int, st: int) -> None:
            events_log.append(f"memset:{dst}:{val}:{nbytes}:{st}")

    rt = FakeRuntime()
    stream = CudaStream(0, runtime=rt)  # type: ignore[arg-type]
    event = CudaEvent(0, runtime=rt)  # type: ignore[arg-type]
    event.record(stream)
    stream.wait_event(event)
    stream.memset_async(999, 0, 64)
    event.close()
    event.close()
    stream.close()
    stream.close()

    assert events_log == [
        "stream_create:0",
        "event_create:0",
        "event_record:202:101",
        "stream_wait:101:202",
        "memset:999:0:64:101",
        "event_destroy:202",
        "stream_sync:0:101",
        "stream_destroy:0:101",
    ]


def test_device_buffer_view_and_native_core_graceful_fallback(tmp_path: Path) -> None:
    """验证 DeviceBufferView 零拷贝视图与缺失 streamvox_core 时安全返回 None。"""
    arr = np.array([[1.5, -2.5], [3.0, 4.0]], dtype=np.float32)
    view = DeviceBufferView.from_numpy(arr)
    assert view.device == "cpu" and view.shape == (2, 2) and view.nbytes == 16
    copied = view.to_numpy()
    np.testing.assert_array_equal(copied, arr)
    copied[0, 0] = 999.0
    assert arr[0, 0] == 1.5

    ort_val = ort.OrtValue.ortvalue_from_numpy(arr)
    ort_view = DeviceBufferView.from_ortvalue(ort_val)
    assert ort_view.data_ptr == ort_val.data_ptr()
    assert ort_view.shape == (2, 2) and ort_view.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(ort_view.to_numpy(), arr)

    assert load_native_core(tmp_path) is None


def test_ort_build_providers_only_disables_cpu_ep_fallback_for_cuda_graph() -> None:
    """CUDA Graph 仅在 disable_cpu_fallback=True 时禁用 CPU EP 分区；False 时保留 CPU EP 且由主后端校验兜底。"""
    opts_plain = Mock()
    providers_plain = OrtSessionFactory._build_providers(
        OrtSessionConfig(backend="cuda", device_id=0, enable_cuda_graph=False, disable_cpu_fallback=True),
        opts_plain,
    )
    opts_plain.add_session_config_entry.assert_not_called()
    assert providers_plain[0][0] == "CUDAExecutionProvider"  # type: ignore[index]
    assert providers_plain[1] == "CPUExecutionProvider"

    opts_graph_strict = Mock()
    providers_graph_strict = OrtSessionFactory._build_providers(
        OrtSessionConfig(backend="cuda", device_id=0, enable_cuda_graph=True, cuda_stream_ptr=1234),
        opts_graph_strict,
    )
    opts_graph_strict.add_session_config_entry.assert_called_once_with("session.disable_cpu_ep_fallback", "1")
    assert len(providers_graph_strict) == 1
    assert providers_graph_strict[0][0] == "CUDAExecutionProvider"  # type: ignore[index]
    assert providers_graph_strict[0][1]["enable_cuda_graph"] == "1"  # type: ignore[index]

    # 含 Shape/Slice 辅助节点的 CUDA Graph（disable_cpu_fallback=False）：保留 CPU EP 分区但不降级主后端。
    opts_graph_partition = Mock()
    providers_graph_partition = OrtSessionFactory._build_providers(
        OrtSessionConfig(
            backend="cuda",
            device_id=0,
            enable_cuda_graph=True,
            disable_cpu_fallback=False,
            cuda_stream_ptr=1234,
        ),
        opts_graph_partition,
    )
    opts_graph_partition.add_session_config_entry.assert_not_called()
    assert len(providers_graph_partition) == 2
    assert providers_graph_partition[0][0] == "CUDAExecutionProvider"  # type: ignore[index]
    assert providers_graph_partition[0][1]["enable_cuda_graph"] == "1"  # type: ignore[index]
    assert providers_graph_partition[1] == "CPUExecutionProvider"


def test_stateful_cuda_graph_runner_stateless_constant_inputs_and_dynamic_fallback() -> None:
    """验证无状态单图模式、常驻输入去重与 update_constant_inputs、以及 gpu_graph_id=-1 动态 IO Binding 回退。"""
    import gc
    import weakref

    stream = _FakeCudaStream()
    created_configs: list[OrtSessionConfig] = []
    run_options_entries: list[dict[str, str]] = []
    run_calls: list[tuple[object, object]] = []
    dynamic_bound_refs: list[weakref.ReferenceType[np.ndarray]] = []
    dynamic_alive_checks: list[bool] = []
    dynamic_output_targets: list[tuple[str, str, int]] = []
    next_ptr = [5000]

    class FakeOrtValue:
        def __init__(self, shape: list[int], dtype_type: object) -> None:
            self.shape = tuple(shape)
            self.dtype_type = dtype_type
            next_ptr[0] += 1
            self._ptr = next_ptr[0]

        def data_ptr(self) -> int:
            return self._ptr

    class FakeRunOptions:
        def __init__(self) -> None:
            self.entries: dict[str, str] = {}
            run_options_entries.append(self.entries)

        def add_run_config_entry(self, key: str, value: str) -> None:
            self.entries[key] = value

    class FakeBinding:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.cpu_input_shapes: dict[str, tuple[int, ...]] = {}
            self.ort_inputs: dict[str, object] = {}
            self.ort_outputs: dict[str, object] = {}
            self.sync_outputs_calls = 0

        def bind_ortvalue_input(self, name: str, val: object) -> None:
            self.ort_inputs[name] = val

        def bind_ortvalue_output(self, name: str, val: object) -> None:
            self.ort_outputs[name] = val

        def bind_cpu_input(self, name: str, arr: np.ndarray) -> None:
            # 仅记录形状与弱引用（模拟 ORT C++ 层仅持裸指针），确保测试真实校验 kept_cpu_arrays 保活。
            self.cpu_input_shapes[name] = tuple(arr.shape)
            dynamic_bound_refs.append(weakref.ref(arr))

        def bind_output(self, name: str, device: str, device_id: int) -> None:
            dynamic_output_targets.append((name, device, device_id))

        def synchronize_outputs(self) -> None:
            self.sync_outputs_calls += 1
            gc.collect()
            if dynamic_bound_refs:
                dynamic_alive_checks.append(dynamic_bound_refs[0]() is not None)

        def copy_outputs_to_cpu(self) -> list[np.ndarray]:
            rows = self.cpu_input_shapes["x"][0]
            return [np.full((rows, 4), 7.0, dtype=np.float32)]

        def get_outputs(self) -> list[object]:
            return [SimpleNamespace(device="cuda", marker="gpu_out")]

    binding_counter = [0]

    class FakeSession:
        def get_inputs(self) -> list[object]:
            return [SimpleNamespace(name=n) for n in ("x", "mu", "t")]

        def get_outputs(self) -> list[object]:
            return [SimpleNamespace(name="velocity")]

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def io_binding(self) -> FakeBinding:
            binding_counter[0] += 1
            return FakeBinding(f"B{binding_counter[0]}")

        def run_with_iobinding(self, binding: FakeBinding, opts: FakeRunOptions) -> None:
            run_calls.append((binding.tag, dict(opts.entries)))
            if opts.entries.get("gpu_graph_id") == "-1" and dynamic_bound_refs:
                gc.collect()
                dynamic_alive_checks.append(dynamic_bound_refs[0]() is not None)

    stream.allocate_host = lambda shape, dtype: _make_fake_pinned(tuple(shape), np.dtype(dtype))  # type: ignore[attr-defined]

    def _fake_create(_path: Path, cfg: OrtSessionConfig) -> FakeSession:
        created_configs.append(cfg)
        return FakeSession()

    fake_ort_mod = SimpleNamespace(
        OrtValue=SimpleNamespace(ortvalue_from_shape_and_type=lambda s, dt, _d, _id: FakeOrtValue(s, dt)),
        RunOptions=FakeRunOptions,
    )

    with patch.object(OrtSessionFactory, "create", side_effect=_fake_create), patch.dict("sys.modules", {"onnxruntime": fake_ort_mod}):
        runner = StatefulCudaGraphRunner(
            Path("locdit.onnx"),
            OrtSessionConfig(backend="cuda", device_id=0, disable_cpu_fallback=False),
            stream=stream,  # type: ignore[arg-type]
            input_specs={
                "x": ((2, 4), np.float32),
                "mu": ((2, 8), np.float32),
                "t": ((2,), np.float32),
            },
            output_specs={"velocity": ((2, 4), np.float32)},
            constant_input_names=("mu",),
        )

    # 1. 无状态单图模式：保留 disable_cpu_fallback=False，只建 1 套绑定，无 ping-pong。
    assert created_configs[0].disable_cpu_fallback is False
    assert created_configs[0].enable_cuda_graph is True
    assert runner._binding_0 is not None and runner._binding_1 is None
    assert runner._run_options_1 is None
    assert runner._initialized is True
    assert runner.output_names == ("velocity",)
    assert {"gpu_graph_id": "0", "disable_synchronize_execution_providers": "1"} in run_options_entries
    assert {"gpu_graph_id": "-1", "disable_synchronize_execution_providers": "1"} in run_options_entries

    runner.warmup()
    assert run_calls == [("B1", {"gpu_graph_id": "0", "disable_synchronize_execution_providers": "1"})]

    # 2. update_constant_inputs 显式预上传常驻输入，后续 step 可省略也可重复传入均只 H2D 一次。
    mu1 = np.ones((2, 8), dtype=np.float32) * 0.5
    with pytest.raises(KeyError, match="constant_input_names"):
        runner.update_constant_inputs({"x": np.zeros((2, 4), dtype=np.float32)})
    runner.update_constant_inputs({"mu": mu1})
    assert runner.h2d_upload_counts["mu"] == 1

    # 省略已上传的 mu 可直接运行；再连续传入相同 mu 共 8 步，总计仍只上传 1 次。
    runner.step({"x": np.zeros((2, 4), dtype=np.float32), "t": np.ones((2,), dtype=np.float32)}, copy_outputs_to_host=("velocity",))
    for idx in range(8):
        runner.step(
            {
                "x": np.full((2, 4), float(idx), dtype=np.float32),
                "mu": mu1,
                "t": np.full((2,), 1.0 - idx * 0.1, dtype=np.float32),
            },
            copy_outputs_to_host=("velocity",),
        )
    assert runner.h2d_upload_counts == {"x": 9, "mu": 1, "t": 9}

    # 换新 patch（mu 值改变）应仅补传一次。
    mu2 = np.ones((2, 8), dtype=np.float32) * 0.9
    runner.step(
        {"x": np.zeros((2, 4), dtype=np.float32), "mu": mu2, "t": np.ones((2,), dtype=np.float32)},
        copy_outputs_to_host=("velocity",),
    )
    assert runner.h2d_upload_counts["mu"] == 2

    # 3. 静态形状 run() 走图 0 快路径；变长批走 gpu_graph_id=-1 IO Binding（保活非连续输入），且不干扰图 0。
    run_calls.clear()
    runner.run({"x": np.zeros((2, 4), dtype=np.float32), "mu": mu2, "t": np.ones((2,), dtype=np.float32)})
    assert run_calls[-1] == ("B1", {"gpu_graph_id": "0", "disable_synchronize_execution_providers": "1"})

    non_contig_x = np.arange(40, dtype=np.float32).reshape(5, 8)[:, ::2]
    assert not non_contig_x.flags["C_CONTIGUOUS"]
    dyn_out = runner.run({"x": non_contig_x, "mu": np.ones((5, 8), dtype=np.float32), "t": np.ones((5,), dtype=np.float32)})
    assert run_calls[-1][1] == {"gpu_graph_id": "-1", "disable_synchronize_execution_providers": "1"}
    assert dynamic_alive_checks == [True, True]
    assert dyn_out["velocity"].shape == (5, 4)  # type: ignore[attr-defined]
    assert dynamic_output_targets[-1] == ("velocity", "cpu", 0)

    # 动态执行后，预捕获图 0 仍可直接重放不受影响；keep_outputs_on_device=True 绑定 CUDA 输出。
    gpu_out = runner.run(
        {"x": non_contig_x, "mu": np.ones((5, 8), dtype=np.float32), "t": np.ones((5,), dtype=np.float32)},
        keep_outputs_on_device=True,
    )
    assert dynamic_output_targets[-1] == ("velocity", "cuda", 0)
    assert gpu_out["velocity"].marker == "gpu_out"  # type: ignore[attr-defined]
    runner.step({"x": np.zeros((2, 4), dtype=np.float32), "t": np.ones((2,), dtype=np.float32)})
    assert run_calls[-1][1] == {"gpu_graph_id": "0", "disable_synchronize_execution_providers": "1"}

    # 4. 动态 run() 入队异常必须先排空流再释放临时连续数组，严防悬垂 DMA 读（回归 #90-1）。
    fail_drain_alive: list[bool] = []
    orig_run_with_iobinding = runner.session.run_with_iobinding  # type: ignore[attr-defined]
    orig_sync = stream.synchronize
    dynamic_bound_refs.clear()

    def _failing_dynamic_run(binding: object, opts: object) -> None:
        if getattr(opts, "entries", {}).get("gpu_graph_id") == "-1":
            raise RuntimeError("dynamic run failed")
        orig_run_with_iobinding(binding, opts)

    def _checking_sync() -> None:
        gc.collect()
        if dynamic_bound_refs:
            # dynamic_bound_refs[0] 对应非连续 x 转出的临时连续数组，唯一强引用即 kept_cpu_arrays。
            fail_drain_alive.append(dynamic_bound_refs[0]() is not None)
        orig_sync()

    runner.session.run_with_iobinding = _failing_dynamic_run  # type: ignore[attr-defined]
    stream.synchronize = _checking_sync  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="dynamic run failed"):
        runner.run({"x": non_contig_x, "mu": np.ones((5, 8), dtype=np.float32), "t": np.ones((5,), dtype=np.float32)})
    assert fail_drain_alive == [True]
    gc.collect()
    # 流排空完成并离开 run() 后，临时连续主机数组应及时释放。
    assert dynamic_bound_refs[0]() is None
    runner.session.run_with_iobinding = orig_run_with_iobinding  # type: ignore[attr-defined]
    stream.synchronize = orig_sync  # type: ignore[method-assign]

    # 5. 动态同步失败同样置位 _failed 毒化保护。
    stream.fail_on_sync = True
    with pytest.raises(RuntimeError, match="sync failed"):
        runner.run({"x": non_contig_x, "mu": np.ones((5, 8), dtype=np.float32), "t": np.ones((5,), dtype=np.float32)})
    assert runner._failed is True
    with pytest.raises(RuntimeError, match="禁止复用"):
        runner.step({"x": np.zeros((2, 4), dtype=np.float32), "t": np.ones((2,), dtype=np.float32)})
    runner.close()

    # 6. warmup() 捕获异常排空流且同步失败置位 _failed 毒化保护（回归 #90-2）。
    stream_w = _FakeCudaStream()
    stream_w.allocate_host = lambda shape, dtype: _make_fake_pinned(tuple(shape), np.dtype(dtype))  # type: ignore[attr-defined]
    with patch.object(OrtSessionFactory, "create", side_effect=_fake_create), patch.dict("sys.modules", {"onnxruntime": fake_ort_mod}):
        w_runner = StatefulCudaGraphRunner(
            Path("locdit.onnx"),
            OrtSessionConfig(backend="cuda", device_id=0, disable_cpu_fallback=False),
            stream=stream_w,  # type: ignore[arg-type]
            input_specs={"x": ((2, 4), np.float32)},
            output_specs={"velocity": ((2, 4), np.float32)},
        )
    w_runner.session.run_with_iobinding = Mock(side_effect=RuntimeError("capture failed"))  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="capture failed"):
        w_runner.warmup()
    assert w_runner._thread_id is None
    assert stream_w.sync_count == 1
    assert w_runner._failed is False

    w_runner.session.run_with_iobinding = Mock()  # type: ignore[attr-defined]
    stream_w.fail_on_sync = True
    with pytest.raises(RuntimeError, match="sync failed"):
        w_runner.warmup()
    assert w_runner._thread_id is None
    assert w_runner._failed is True
    with pytest.raises(RuntimeError, match="禁止复用"):
        w_runner.warmup()
    w_runner.close()


def test_cuda_runtime_uses_llama_consumer_scope(tmp_path: Path) -> None:
    """CudaRuntime 仅需 cudart64_12，必须使用 consumer='llama' 兼容仅装 llama-cuda 的环境。"""
    filename = "cudart64_12.dll" if os.name == "nt" else "libcudart.so.12"
    (tmp_path / filename).write_bytes(b"fake")
    fake_lib = Mock()
    with patch("streamvox.backends.cuda.initialize_nvidia_runtime") as init_nv, patch(
        "streamvox.backends.cuda.nvidia_library_directories", return_value=(tmp_path,)
    ) as list_dirs, patch.object(ct, "WinDLL" if os.name == "nt" else "CDLL", return_value=fake_lib):
        CudaRuntime()
    init_nv.assert_called_once_with(consumer="llama", required=True)
    list_dirs.assert_called_once_with(consumer="llama")


def test_device_buffer_view_cuda_to_numpy_does_not_leak_stream_buffers() -> None:
    """连续调用 CUDA DeviceBufferView.to_numpy(stream) 不得向 stream._buffers 永久积累锁页缓冲。"""
    freed: list[int] = []
    backing_arrays: list[np.ndarray] = []

    class FakeAllocRuntime:
        def set_device(self, _dev: int) -> None:
            pass

        def stream_create_non_blocking(self, _dev: int) -> int:
            return 55

        def stream_synchronize(self, _dev: int, _ptr: int) -> None:
            pass

        def stream_destroy(self, _dev: int, _ptr: int) -> None:
            pass

        def host_alloc(self, nbytes: int) -> int:
            buf = np.zeros(nbytes, dtype=np.uint8)
            backing_arrays.append(buf)
            return int(buf.ctypes.data)

        def free_host(self, ptr: int) -> None:
            freed.append(ptr)

        def memcpy_async(self, dst: int, _src: int, nbytes: int, _kind: int, _st: int) -> None:
            ct.memset(dst, 0, nbytes)

    rt = FakeAllocRuntime()
    stream = CudaStream(0, runtime=rt)  # type: ignore[arg-type]
    view = DeviceBufferView(data_ptr=0x1000, shape=(2, 2), dtype=np.dtype(np.float32), device="cuda", device_id=0)
    try:
        for _ in range(5):
            out = view.to_numpy(stream)
            assert out.shape == (2, 2)
        assert len(stream._buffers) == 0
        assert len(freed) == 5
    finally:
        stream.close()


def test_ort_graph_runner_keeps_non_contiguous_cpu_input_alive_until_sync() -> None:
    """OrtGraphRunner.run() 在 CUDA IO Binding 期间必须保活非连续视图转出的临时连续数组。"""
    import gc
    import weakref

    bound_refs: list[weakref.ReferenceType[np.ndarray]] = []
    alive_during_run: list[bool] = []

    class FakeBinding:
        def bind_cpu_input(self, _name: str, arr: np.ndarray) -> None:
            bound_refs.append(weakref.ref(arr))

        def bind_output(self, _name: str, _dev: str, _dev_id: int) -> None:
            pass

        def synchronize_outputs(self) -> None:
            gc.collect()
            alive_during_run.append(bound_refs[0]() is not None)

        def copy_outputs_to_cpu(self) -> list[np.ndarray]:
            return [np.ones((2, 2), dtype=np.float32)]

    class FakeSession:
        def io_binding(self) -> FakeBinding:
            return FakeBinding()

        def run_with_iobinding(self, _binding: FakeBinding) -> None:
            gc.collect()
            alive_during_run.append(bound_refs[0]() is not None)

    runner = OrtGraphRunner.__new__(OrtGraphRunner)
    runner.backend = "cuda"
    runner.device_id = 0
    runner.output_names = ("y",)
    runner.session = FakeSession()
    runner._closed = False

    non_contig = np.arange(16, dtype=np.float32).reshape(4, 4)[:, ::2]
    assert not non_contig.flags["C_CONTIGUOUS"]
    res = runner.run({"x": non_contig})
    assert alive_during_run == [True, True]
    assert res["y"].shape == (2, 2)  # type: ignore[attr-defined]


def test_llama_import_seq_state_zero_vs_partial_and_fixed_slot_missing_scale_guard() -> None:
    """import_seq_state 在原生返回 0 时平滑返回 0、部分恢复抛异常；无 scale 槽位拒绝静默忽略非 1.0 缩放。"""
    ctx = LlamaContext.__new__(LlamaContext)
    ctx._lock = RLock()
    ctx._closed = False
    ctx.handle = 999
    ctx._api = SimpleNamespace(llama_state_seq_set_data=Mock(side_effect=[0, 5]))  # type: ignore[assignment]

    assert ctx.import_seq_state(0, bytearray(16)) == 0
    with pytest.raises(RuntimeError, match="恢复字节不匹配"):
        ctx.import_seq_state(0, bytearray(16))

    # Fixed-Slot 无 scale 槽位时：scale=1.0 允许，scale=0.5 必须显式报错。
    fake_runner = SimpleNamespace(
        fixed_slot_specs={"lora_a": ((4, 8), np.dtype(np.float32))},
        update_fixed_slot_buffers=Mock(),
    )
    mgr = OrtLoraManager(mode=OrtLoraMode.FIXED_SLOT)
    mgr.apply_fixed_slots(fake_runner, {"lora_a": np.ones((2, 8), dtype=np.float32)}, scale=1.0)  # type: ignore[arg-type]
    fake_runner.update_fixed_slot_buffers.assert_called_once()
    with pytest.raises(ValueError, match="未声明 scale 槽位"):
        mgr.apply_fixed_slots(fake_runner, {"lora_a": np.ones((2, 8), dtype=np.float32)}, scale=0.5)  # type: ignore[arg-type]
