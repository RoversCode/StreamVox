"""验证统一 Layer 1 llama.cpp 绑定永不调用 os.chdir 也不破坏调用方工作目录。"""

from __future__ import annotations

import ast
import ctypes as ct
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from streamvox.backends.llama import native as llama_native
from streamvox.backends.llama import runtime as llama_runtime


def test_backends_llama_source_never_calls_chdir_or_os_exit() -> None:
    """静态 AST 审计：Layer 1 llama 绑定彻底杜绝 os.chdir 与 os._exit 强杀钩子。"""
    llama_dir = Path(__file__).resolve().parents[1] / "streamvox" / "backends" / "llama"
    forbidden = {"chdir", "_exit"}
    violations: list[str] = []
    for py_file in sorted(llama_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                violations.append(f"{py_file.name}:{node.lineno}: .{node.attr}")
    assert not violations, violations


def test_llama_model_load_never_changes_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """无论加载成功还是原生层失败，LlamaModel 初始化全程不修改进程当前工作目录。"""
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    model_path = caller_dir / "tiny.gguf"
    model_path.write_bytes(b"fixture")
    monkeypatch.chdir(caller_dir)

    def forbid_chdir(_path: object) -> None:
        pytest.fail("统一 backends/llama 禁止调用 os.chdir()")

    monkeypatch.setattr(os, "chdir", forbid_chdir)

    fake_params = llama_native.ModelParams()
    fake_api = SimpleNamespace(
        device=Mock(return_value=123),
        llama_model_default_params=Mock(return_value=fake_params),
        llama_model_load_from_file=Mock(return_value=456),
        llama_model_n_embd=Mock(return_value=64),
        llama_model_n_embd_inp=Mock(return_value=64),
        llama_model_n_embd_out=Mock(return_value=64),
        llama_model_n_layer=Mock(return_value=2),
        llama_model_rope_type=Mock(return_value=0),
        llama_model_get_vocab=Mock(return_value=789),
        llama_vocab_n_tokens=Mock(return_value=128),
        llama_vocab_eos=Mock(return_value=2),
        llama_vocab_bos=Mock(return_value=1),
        llama_model_is_recurrent=Mock(return_value=False),
        llama_model_free=Mock(),
    )

    model = llama_runtime.LlamaModel(model_path, backend="cpu", api=fake_api)  # type: ignore[arg-type]
    try:
        assert Path.cwd() == caller_dir
        called_path = fake_api.llama_model_load_from_file.call_args[0][0]
        assert Path(called_path.decode("utf-8")) == model_path.resolve()
    finally:
        model.close()
    assert Path.cwd() == caller_dir

    # 模拟原生加载失败（返回空指针与抛出异常），cwd 仍保持原样。
    fake_api.llama_model_load_from_file.return_value = None
    with pytest.raises(RuntimeError):
        llama_runtime.LlamaModel(model_path, backend="cpu", api=fake_api)  # type: ignore[arg-type]
    assert Path.cwd() == caller_dir

    fake_api.llama_model_load_from_file.side_effect = RuntimeError("模拟原生加载失败")
    with pytest.raises(RuntimeError, match="模拟原生加载失败"):
        llama_runtime.LlamaModel(model_path, backend="cpu", api=fake_api)  # type: ignore[arg-type]
    assert Path.cwd() == caller_dir


def test_native_library_dll_directory_failure_preserves_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """动态库目录注册失败时同样不得影响调用方当前工作目录。"""
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.chdir(caller_dir)

    def fail_add_dll_dir(_path: str) -> None:
        raise OSError("模拟目录注册失败")

    # 不改全局 os.name，否则 PosixPath 的构造也会切到 Windows。
    from types import SimpleNamespace
    monkeypatch.setattr(llama_native, "os", SimpleNamespace(name="nt", add_dll_directory=fail_add_dll_dir))
    with pytest.raises(OSError, match="模拟目录注册失败"):
        llama_native.NativeLibrary(bin_dir)
    assert Path.cwd() == caller_dir
    _ = ct  # 保留 ctypes 可用性校验
