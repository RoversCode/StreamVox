"""Exercise the actual Qwen ORT and GGML call sites without requiring a CUDA driver."""

from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from streamvox.backends import NativeCoreBridge
from streamvox.backends.llama.runtime import LlamaContext, LlamaContextConfig
from streamvox.backends.ort.session import OrtSessionConfig, OrtSessionFactory
from streamvox.families.qwen3.vocoder import STATE_IO_PAIRS, Qwen3Vocoder
from streamvox.stages import (
    DepthLoopSpec,
    DepthPredictorStage,
    SamplingParams,
    UnifiedSampler,
)
from tests.test_core_native import FakeCoreCLib, _FakeDepthModel


def _llama(enter, device=0, backend="cuda"):
    api = SimpleNamespace(
        llama_context_default_params=SimpleNamespace,
        llama_init_from_model=lambda *_: 1,
        llama_n_batch=lambda _: 4,
        llama_decode=lambda *_: enter() or 0,
        llama_free=lambda _: None,
    )
    model = SimpleNamespace(
        handle=1, api=api, backend=backend, device_id=device, vocab_size=64
    )
    ctx = LlamaContext(model, LlamaContextConfig(n_ctx=4))
    batch = SimpleNamespace(fill_tokens=lambda *_: object())
    try:
        with patch.object(ctx, "_get_batch", return_value=batch):
            ctx.decode_tokens(
                np.array([1]), np.array([0]), np.array([0]), extract_logits=False
            )
    finally:
        ctx.close()


def _native_depth(enter):
    # The optional native loop calls llama_decode inside C++, bypassing Python's LlamaContext.
    model = _FakeDepthModel(vocab_size=64, hidden_size=32)
    model.backend, model.device_id = "cuda", 0
    bridge = NativeCoreBridge(FakeCoreCLib())
    stage = DepthPredictorStage(
        stage_id="predictor",
        model=model,
        context_config=object(),
        loop_spec=DepthLoopSpec(
            num_codebooks=5,
            prefill_tokens=1,
            token_offset_stride=16,
            logit_slice_size=16,
        ),
        native_core=bridge,
    )
    call = bridge.decode_depth_frame

    def observe(*args, **kwargs):
        enter()
        return call(*args, **kwargs)

    try:
        with patch.object(bridge, "decode_depth_frame", side_effect=observe):
            stage.decode_frame(
                np.ones((1, 1, 32), dtype=np.float32),
                n_steps=3,
                sampler=UnifiedSampler(seed=0),
                sampling_params=SamplingParams(do_sample=False),
                step_input_mode="token",
            )
    finally:
        stage.close()


def _vocoder(enter):
    # A cuDNN plan miss can synchronize the whole context inside run_with_iobinding.
    binding = SimpleNamespace(
        bind_output=lambda *_: None,
        get_outputs=lambda: [SimpleNamespace(data_ptr=lambda: 1)],
    )
    session = SimpleNamespace(
        io_binding=lambda: binding, run_with_iobinding=lambda *_: enter()
    )
    session.get_inputs = lambda: [SimpleNamespace(type="tensor(float16)")]
    runner = SimpleNamespace(
        session=session,
        output_names=["valid_samples"],
        backend="cuda",
        device_id=0,
        providers=(),
    )
    stream = SimpleNamespace(
        device_id=0,
        activate=lambda: None,
        copy_d2h_async=lambda *_: None,
        synchronize=lambda: None,
    )
    with (
        patch("streamvox.families.qwen3.vocoder.OrtGraphRunner", return_value=runner),
        patch.object(Qwen3Vocoder, "_init_cuda_async_resources"),
    ):
        decoder = Qwen3Vocoder(
            "decoder.onnx", OrtSessionConfig(backend="cuda"), cuda_stream=stream
        )
    decoder._cuda_run_options = object()
    decoder._valid_pinned = SimpleNamespace(data_ptr=1, array=np.array([0]))
    decoder._run_cuda_stream_isolated({})


def _overlap(first, second):
    inside, attempted, entered, release = Event(), Event(), Event(), Event()

    def hold():
        inside.set()
        assert release.wait(5)

    def contender():
        attempted.set()
        second(entered.set)

    with ThreadPoolExecutor(2) as pool:
        active = pool.submit(first, hold)
        try:
            assert inside.wait(3)
            pending = pool.submit(contender)
            assert attempted.wait(3)
            overlap = entered.wait(0.25)
        finally:
            release.set()
        active.result(timeout=3)
        pending.result(timeout=3)
        assert entered.is_set()
    return overlap


@pytest.mark.parametrize("producer", [_llama, _native_depth])
def test_qwen_context_sync_excludes_same_gpu_capture_in_both_orders(producer):
    assert not _overlap(producer, _vocoder)
    assert not _overlap(_vocoder, producer)


@pytest.mark.parametrize("producer", [_llama, _native_depth])
def test_voice_snapshot_waits_for_same_gpu_capture_in_both_orders(producer):
    def snapshot(enter):
        session = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(type="tensor(float16)")]
        )
        runner = SimpleNamespace(session=session, backend="cuda", providers=())
        with patch(
            "streamvox.families.qwen3.vocoder.OrtGraphRunner", return_value=runner
        ):
            decoder = Qwen3Vocoder("decoder.onnx", OrtSessionConfig(backend="cuda"))

        def readback():
            enter()
            return np.array([42])

        decoder._state_values["pre_conv_history"] = SimpleNamespace(numpy=readback)
        assert decoder.snapshot_state()["pre_conv_history"].item() == 42

    assert not _overlap(producer, snapshot)
    assert not _overlap(snapshot, producer)


def test_qwen_sync_does_not_serialize_other_devices_or_independent_producers():
    assert _overlap(_vocoder, lambda enter: _llama(enter, device=1))
    assert _overlap(_vocoder, lambda enter: _llama(enter, backend="cpu"))
    assert _overlap(_llama, _llama)


def test_cuda_conv1d_layout_is_local_to_qwen(monkeypatch, tmp_path):
    class StopAfterConfiguration(Exception):
        pass

    providers = []

    def record(path, config):
        providers.append(OrtSessionFactory._build_providers(config, SimpleNamespace()))
        raise StopAfterConfiguration

    config = OrtSessionConfig(backend="cuda", device_id=1, use_tf32=False)
    monkeypatch.setattr(OrtSessionFactory, "create", staticmethod(record))
    with pytest.raises(StopAfterConfiguration):
        Qwen3Vocoder(
            tmp_path / "decoder.onnx", config, cuda_stream=SimpleNamespace(address=123)
        )
    name, options = providers[0][0]
    assert name == "CUDAExecutionProvider"
    assert options.get("cudnn_conv1d_pad_to_nc1d") == "1"
    assert options["device_id"] == 1
    assert options["user_compute_stream"] == "123"
    assert options["use_tf32"] == "0"
    assert (
        "cudnn_conv1d_pad_to_nc1d"
        not in OrtSessionFactory._build_providers(config, SimpleNamespace())[0][1]
    )


@pytest.mark.parametrize("backend", ["cuda", "tensorrt"])
@pytest.mark.parametrize("stage", ["session", "host_copy"])
def test_qwen_no_private_stream_protects_inference_and_synchronous_readback(
    backend, stage
):
    def synchronous(enter):
        def readback():
            if stage == "host_copy":
                enter()
            return np.array([0])

        def run(*args, **kwargs):
            if stage == "session":
                enter()
            state = {name: np.zeros(1) for _, name in STATE_IO_PAIRS}
            return dict(state, valid_samples=SimpleNamespace(numpy=readback))

        session = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(type="tensor(float16)")]
        )
        runner = SimpleNamespace(
            session=session, backend=backend, run=run, device_id=0, providers=()
        )
        with patch(
            "streamvox.families.qwen3.vocoder.OrtGraphRunner", return_value=runner
        ):
            decoder = Qwen3Vocoder("decoder.onnx", OrtSessionConfig(backend=backend))
        decoder.decode_chunk(np.zeros((8, 16), dtype=np.int64), frame_offset=0)

    assert not _overlap(_llama, synchronous)


def test_cuda_provider_initialization_waits_for_other_engine_capture(
    monkeypatch, tmp_path
):
    import sys

    from streamvox.backends.ort import session

    def create(enter):
        def new_session(*args, **kwargs):
            enter()
            return SimpleNamespace(
                get_providers=lambda: ["CUDAExecutionProvider"],
                disable_fallback=lambda: None,
            )

        ort = SimpleNamespace(
            SessionOptions=lambda: SimpleNamespace(
                add_session_config_entry=lambda *_: None
            ),
            GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=1),
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=1),
            InferenceSession=new_session,
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", ort)
        monkeypatch.setattr(
            session, "ensure_single_onnxruntime_distribution", lambda: None
        )
        monkeypatch.setattr(session, "initialize_nvidia_runtime", lambda **kw: None)
        session.OrtSessionFactory.create(
            tmp_path / "decoder.onnx", session.OrtSessionConfig(backend="cuda")
        )

    assert not _overlap(_llama, create)


def test_failed_device_calls_release_both_sides():
    from streamvox.backends.cuda import cuda_graph_guard

    def fail():
        raise RuntimeError("injected failure")

    for call in (_llama, _vocoder, _native_depth):
        with pytest.raises(RuntimeError, match="injected failure"):
            call(fail)
        guard = cuda_graph_guard(0)
        assert not guard._captures and not guard._syncs


@pytest.mark.parametrize("scope", ["may_capture", "may_synchronize"])
def test_interruption_on_registration_does_not_leave_a_gpu_busy(scope):
    from streamvox.backends.cuda import CudaGraphGuard

    class InterruptOnce(Condition):
        pending = True

        def __exit__(self, *args):
            super().__exit__(*args)
            if self.pending:
                self.pending = False
                raise KeyboardInterrupt

    guard = CudaGraphGuard()
    guard._condition = InterruptOnce()
    with pytest.raises(KeyboardInterrupt), getattr(guard, scope)():
        pytest.fail("registration should have been interrupted")
    assert not guard._captures and not guard._syncs


def test_pending_sync_drains_all_captures_before_new_decodes():
    from streamvox.backends.cuda import cuda_graph_guard

    # Both decode calls are already inside llama.cpp when ORT requests the device.
    guard = cuda_graph_guard(0)
    first, second, sync, late = Event(), Event(), Event(), Event()
    leave_first, leave_second, leave_sync = Event(), Event(), Event()
    order = []

    def block(marker, release):
        marker.set()
        assert release.wait(5)

    def perform_sync():
        order.append("sync")
        block(sync, leave_sync)

    def resume_decode():
        order.append("decode")
        late.set()

    with ThreadPoolExecutor(4) as pool:
        a = pool.submit(_llama, lambda: block(first, leave_first))
        b = pool.submit(_llama, lambda: block(second, leave_second))
        try:
            assert first.wait(2) and second.wait(2)
            writer = pool.submit(_vocoder, perform_sync)
            # Wait until the writer is registered, independently of thread scheduling.
            with guard._condition:
                assert guard._condition.wait_for(lambda: bool(guard._syncs), timeout=1)
            last = pool.submit(_llama, resume_decode)
            leave_first.set()
            a.result(2)
            assert not sync.is_set() and not late.is_set()
            leave_second.set()
            b.result(2)
            assert sync.wait(2)
            assert not late.is_set()
        finally:
            leave_first.set()
            leave_second.set()
            leave_sync.set()
        writer.result(2)
        last.result(2)
    assert order == ["sync", "decode"]


def test_real_qwen_cuda_returns_second_block_before_building_the_third(
    tmp_path, monkeypatch
):
    """Opt-in integration check on one GPU, including an interrupted request and a retry."""
    import os
    from contextlib import closing
    from pathlib import Path

    from streamvox import TTSEngine
    from streamvox.families.qwen3.runtime import Qwen3Runtime

    model = os.environ.get("STREAMVOX_TEST_QWEN_CUDA")
    if not model:
        pytest.skip(
            "Set STREAMVOX_TEST_QWEN_CUDA to a Qwen 1.7B model directory on a CUDA host"
        )

    original = Qwen3Runtime._produce_segment_frames
    produced = 0

    def count_frames(self, **kwargs):
        nonlocal produced
        with closing(original(self, **kwargs)) as frames:
            for frame in frames:
                produced += 1
                yield frame

    monkeypatch.setattr(Qwen3Runtime, "_produce_segment_frames", count_frames)
    with TTSEngine(
        model=Path(model),
        device="gpu:0",
        llama_backend="cuda",
        onnx_provider="cuda",
        voice_store_dir=tmp_path / "voices",
    ) as engine:
        voice = engine.create_voice(
            "test",
            audio_path=os.environ["STREAMVOX_TEST_AUDIO"],
            prompt_text=os.environ["STREAMVOX_TEST_TRANSCRIPT"],
            persist=False,
        )
        text = "今天是二零二六年十二月二十日，下午三点半还有一场会。"
        for _ in range(2):
            produced = 0
            with closing(
                engine.stream(
                    text, voice=voice, first_chunk_frames=8, seed=42, language="chinese"
                )
            ) as stream:
                assert next(stream).size == 4 * 1920
                assert produced == 8
                assert next(stream).size == 12 * 1920
                assert produced == 20
