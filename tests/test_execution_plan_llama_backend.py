"""验证 GGUF 模型家族的统一执行计划构建与 TTSEngine 后端参数下发行为。"""

from __future__ import annotations

from pathlib import Path
import types
import unittest
from unittest.mock import patch

from streamvox.backends.device import BackendStatus, build_execution_plan
from streamvox.engine import TTSEngine
from streamvox.families import FamilyRegistry, RuntimeInfo
from streamvox.families.qwen3 import Qwen3TTSClone17BFamily
from streamvox.families.s2_pro import S2Pro4BGGUFFamily
from streamvox.families.voxcpm2 import VoxCPM2Family


class ExecutionPlanLlamaBackendTests(unittest.TestCase):
    """验证统一执行计划中 llama_backend 与 onnx_provider 的独立传播行为。"""

    def test_qwen3_plan_only_sets_llama_backend_preference(self) -> None:
        plan = build_execution_plan(
            "gpu:2",
            families=Qwen3TTSClone17BFamily().required_backends,
            llama_backend="vulkan",
        )

        self.assertEqual(plan.get("llama").backend_preference, "vulkan")
        self.assertIsNone(plan.get("onnx").backend_preference)
        self.assertEqual(plan.get("llama").device_index, 2)

    def test_s2_pro_plan_only_sets_llama_backend_preference(self) -> None:
        plan = build_execution_plan(
            "gpu:1",
            families=S2Pro4BGGUFFamily().required_backends,
            llama_backend="cuda",
        )

        self.assertEqual(plan.get("llama").backend_preference, "cuda")
        self.assertIsNone(plan.get("onnx").backend_preference)
        self.assertEqual(plan.get("llama").device_index, 1)

    def test_voxcpm2_plan_only_sets_llama_backend_preference(self) -> None:
        plan = build_execution_plan(
            "gpu",
            families=VoxCPM2Family().required_backends,
            llama_backend="vulkan",
        )

        self.assertEqual(plan.get("llama").backend_preference, "vulkan")
        self.assertIsNone(plan.get("onnx").backend_preference)
        self.assertEqual(plan.get("llama").device_index, 0)


class TTSEngineLlamaBackendForwardingTests(unittest.TestCase):
    """验证 TTSEngine 是否把 execution_plan 中的 llama_backend 正确下发给 family.load_runtime。"""

    def setUp(self) -> None:
        self.requests: list[object] = []
        self.fake_family = self._build_fake_family()
        self.registry = FamilyRegistry({"fake-model": self.fake_family})

    def _build_fake_family(self) -> types.SimpleNamespace:
        def load_runtime(request):
            self.requests.append(request)
            llama_target = request.execution_plan.get("llama")
            actual_llama = (llama_target.backend_preference if llama_target else None) or "cpu"
            return types.SimpleNamespace(
                model_name="fake-model",
                sample_rate=24000,
                backend_status=BackendStatus(llama_backend=actual_llama, onnx_backend="cpu"),
                runtime_info=RuntimeInfo(
                    model="fake-model",
                    family="FakeFamily",
                    bundle_loaded=True,
                    asset_count=0,
                    compat_fingerprint="fake-fp",
                ),
                warmup_for_init=lambda: None,
                shutdown=lambda: None,
            )

        return types.SimpleNamespace(
            model_name="fake-model",
            required_backends=("llama", "onnx"),
            supported_adapter_stages=(),
            load_runtime=load_runtime,
            get_text_preprocess_config=lambda: None,
            get_hardware_profile=lambda: None,
        )

    def _build_fake_voice_store(self, *_args, **_kwargs):
        return types.SimpleNamespace(
            list_ids=lambda: [],
            clear_memory_cache=lambda: None,
        )

    def test_engine_defaults_llama_backend_to_none(self) -> None:
        with (
            patch.object(TTSEngine, "_resolve_model_init", return_value=("fake-model", Path.cwd())),
            patch("streamvox.engine.VoiceStore", side_effect=self._build_fake_voice_store),
            patch("streamvox.engine.assess_and_log_hardware", return_value=None),
        ):
            engine = TTSEngine(
                model="fake-model",
                device="gpu:1",
                verify_model_sha256=False,
                registry=self.registry,
            )
            engine.shutdown()

        self.assertEqual(len(self.requests), 1)
        plan = self.requests[0].execution_plan
        self.assertEqual(plan.raw_device, "gpu:1")
        self.assertIsNone(plan.get("llama").backend_preference)
        self.assertEqual(plan.get("llama").device_index, 1)

    def test_engine_forwards_explicit_llama_backend(self) -> None:
        with (
            patch.object(TTSEngine, "_resolve_model_init", return_value=("fake-model", Path.cwd())),
            patch("streamvox.engine.VoiceStore", side_effect=self._build_fake_voice_store),
            patch("streamvox.engine.assess_and_log_hardware", return_value=None),
        ):
            engine = TTSEngine(
                model="fake-model",
                device="gpu:0",
                llama_backend="vulkan",
                verify_model_sha256=False,
                registry=self.registry,
            )
            engine.shutdown()

        self.assertEqual(len(self.requests), 1)
        plan = self.requests[0].execution_plan
        self.assertEqual(plan.raw_device, "gpu:0")
        self.assertEqual(plan.get("llama").backend_preference, "vulkan")
        self.assertEqual(plan.get("llama").mode, "gpu")
        self.assertEqual(plan.get("llama").device_index, 0)


if __name__ == "__main__":
    unittest.main()
