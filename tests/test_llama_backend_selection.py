"""验证统一 Layer 1 GGUF backend 显式选择与严禁静默回退契约。"""

from __future__ import annotations

import unittest

from streamvox.backends.device import ExecutionTarget, select_llama_backend


class SelectLlamaBackendTests(unittest.TestCase):
    """验证 GGUF backend 显式选择、严格拒绝回退与非严格降级告警规则。"""

    def test_auto_selects_first_available_packaged_backend(self) -> None:
        resolution = select_llama_backend(
            target=ExecutionTarget(family="llama", mode="auto", device_index=1),
            model_label="test-model",
            packaged_backends=("cuda", "vulkan"),
            availability_checker=lambda backend: backend == "vulkan",
        )

        self.assertEqual(resolution.backend, "vulkan")
        self.assertEqual(resolution.gpu_index, 1)

    def test_explicit_vulkan_selects_vulkan_when_available(self) -> None:
        resolution = select_llama_backend(
            target=ExecutionTarget(family="llama", mode="gpu", device_index=0, backend_preference="vulkan"),
            model_label="test-model",
            packaged_backends=("cuda", "vulkan"),
            availability_checker=lambda backend: backend == "vulkan",
        )

        self.assertEqual(resolution.backend, "vulkan")
        self.assertEqual(resolution.gpu_index, 0)

    def test_explicit_vulkan_raises_when_not_packaged(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "未打包"):
            select_llama_backend(
                target=ExecutionTarget(family="llama", mode="gpu", device_index=0, backend_preference="vulkan"),
                model_label="test-model",
                packaged_backends=("cuda",),
                availability_checker=lambda _backend: True,
            )

    def test_device_cpu_strict_rejects_conflicting_explicit_backend(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "拒绝静默回退"):
            select_llama_backend(
                target=ExecutionTarget(family="llama", mode="cpu", device_index=None, backend_preference="vulkan"),
                model_label="test-model",
                strict_explicit=True,
                packaged_backends=("cuda", "vulkan"),
                availability_checker=lambda backend: backend == "vulkan",
            )

    def test_device_cpu_non_strict_ignores_explicit_backend_and_warns(self) -> None:
        with self.assertLogs("AppLogger", level="WARNING") as captured:
            resolution = select_llama_backend(
                target=ExecutionTarget(family="llama", mode="cpu", device_index=None, backend_preference="vulkan"),
                model_label="test-model",
                strict_explicit=False,
                packaged_backends=("cuda", "vulkan"),
                availability_checker=lambda backend: backend == "vulkan",
            )

        self.assertEqual(resolution.backend, "cpu")
        self.assertIn("已忽略显式 llama_backend=vulkan", "\n".join(captured.output))

    def test_explicit_cuda_unavailable_strict_rejects_fallback(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "拒绝回退"):
            select_llama_backend(
                target=ExecutionTarget(family="llama", mode="gpu", device_index=0, backend_preference="cuda"),
                model_label="test-model",
                strict_explicit=True,
                packaged_backends=("cuda", "vulkan"),
                availability_checker=lambda backend: backend == "vulkan",
            )

    def test_explicit_cuda_unavailable_non_strict_warns_and_falls_back_to_vulkan(self) -> None:
        with self.assertLogs("AppLogger", level="WARNING") as captured:
            resolution = select_llama_backend(
                target=ExecutionTarget(family="llama", mode="gpu", device_index=0, backend_preference="cuda"),
                model_label="test-model",
                strict_explicit=False,
                packaged_backends=("cuda", "vulkan"),
                availability_checker=lambda backend: backend == "vulkan",
            )

        self.assertEqual(resolution.backend, "vulkan")
        joined_logs = "\n".join(captured.output)
        self.assertIn("显式 cuda 不可用", joined_logs)
        self.assertIn("已回退到 vulkan", joined_logs)


if __name__ == "__main__":
    unittest.main()
