"""验证 Breeze2 混合文本编码器的零 ORT 查表壳 memmap 查表、输入透传、安全边界与资源释放。"""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from streamvox.families.breeze import text


class FakeRunner:
    """观察主干输入与关闭过程，不加载真实 ONNX 或访问显卡。"""

    def __init__(self, model_path, config):
        self.model_path = Path(model_path)
        self.config = config
        self.providers = ("CUDAExecutionProvider",) if config.backend == "cuda" else ("CPUExecutionProvider",)
        self.calls = []
        self.close_count = 0

    def run(self, feeds, *, keep_outputs_on_device=False):
        assert keep_outputs_on_device is False
        self.calls.append(feeds)
        return {"embeddings": feeds["lookup_embeddings"]}

    def close(self):
        self.close_count += 1


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """提供含非对齐偏移和额外尾部数据的合法单精度外部表。"""
    ckpt = tmp_path / "ckpt"
    weights = ckpt / "weights"
    weights.mkdir(parents=True)
    table = np.arange(21, dtype=np.float32).reshape(7, 3) / np.float32(10)
    prefix = b"header!"
    (weights / "text.bin").write_bytes(prefix + table.tobytes() + b"tail")
    (ckpt / "text_encoder_trunk.onnx").write_bytes(b"fake graph")
    metadata = {
        "version": 1,
        "lookup_input_name": "lookup_embeddings",
        "embedding": {
            "initializer_name": "token_embedding",
            "location": "weights/text.bin",
            "offset": len(prefix),
            "length": table.nbytes,
            "shape": list(table.shape),
            "dtype": "float32",
        },
    }
    (ckpt / "text_encoder_lookup.json").write_text(json.dumps(metadata), encoding="utf-8")
    runners = []

    def create_runner(model_path, config):
        runner = FakeRunner(model_path, config)
        runners.append(runner)
        return runner

    monkeypatch.setattr(text, "OrtGraphRunner", create_runner)
    return SimpleNamespace(ckpt=ckpt, table=table, metadata=metadata, runners=runners)


def test_lookup_preserves_raw_float32_and_passes_original_eoi_inputs(checkpoint):
    """直接通过只读 memmap 查表零 ORT 壳，并将原编号、掩码和查表结果传给主干。"""
    encoder = text.HybridTextEncoder(checkpoint.ckpt, backend="cuda", device_id=2)
    try:
        ids = np.array([[5, 0, 6], [2, 3, 1]], dtype=np.int64)
        mask = np.array([[1, 1, 1], [1, 1, 0]], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        output = encoder.run(feeds)
        assert len(checkpoint.runners) == 1
        runner = checkpoint.runners[0]
        assert runner.model_path == checkpoint.ckpt / "text_encoder_trunk.onnx"
        assert runner.config.backend == encoder.backend == "cuda"
        assert runner.config.device_id == encoder.device_id == 2
        assert set(feeds) == {"input_ids", "attention_mask"}
        lookup = runner.calls[0]["lookup_embeddings"]
        np.testing.assert_array_equal(lookup, checkpoint.table[ids])
        assert lookup.dtype == np.float32 and lookup.flags.c_contiguous
        np.testing.assert_array_equal(output["embeddings"], lookup)
        assert encoder._table.mode == "r" and not encoder._table.flags.writeable

        with pytest.raises(ValueError, match="超出嵌入表范围"):
            encoder.run({"input_ids": np.array([[5, -1]], dtype=np.int64), "attention_mask": np.ones((1, 2), dtype=np.int64)})
    finally:
        encoder.close()


def test_close_releases_runner_and_mapping(checkpoint):
    """重复关闭安全，主干会话与只读 memmap 句柄均被正确释放。"""
    original = (checkpoint.ckpt / "weights/text.bin").read_bytes()
    encoder = text.HybridTextEncoder(checkpoint.ckpt, backend="cuda")
    mapping = encoder._table._mmap
    encoder.close()
    encoder.close()
    assert encoder._runner is None and encoder._table is None
    assert mapping.closed
    assert checkpoint.runners[0].close_count == 1
    assert (checkpoint.ckpt / "weights/text.bin").read_bytes() == original
    with pytest.raises(RuntimeError, match="已关闭"):
        encoder.run({"input_ids": np.array([[1]]), "attention_mask": np.array([[1]])})


def test_failed_runner_construction_closes_the_mapping(checkpoint, monkeypatch):
    """主干会话构造失败时，已打开的只读 memmap 映射必须立即关闭。"""
    mappings = []
    real_memmap = np.memmap

    def record_mapping(*args, **kwargs):
        mapping = real_memmap(*args, **kwargs)
        mappings.append(mapping)
        return mapping

    def fail_runner(*_args, **_kwargs):
        raise RuntimeError("模拟主干加载失败")

    monkeypatch.setattr(text.np, "memmap", record_mapping)
    monkeypatch.setattr(text, "OrtGraphRunner", fail_runner)
    with pytest.raises(RuntimeError, match="模拟主干加载失败"):
        text.HybridTextEncoder(checkpoint.ckpt, backend="cuda")
    assert len(mappings) == 1 and mappings[0]._mmap.closed


@pytest.mark.parametrize(
    "field, value",
    [
        ("dtype", "float16"),
        ("dtype", "<f4"),
        ("shape", [7]),
        ("shape", [7, 0]),
        ("shape", [7, -3]),
        ("shape", [True, 3]),
        ("shape", ["7", 3]),
        ("offset", -1),
        ("offset", 1.5),
        ("offset", True),
        ("length", 83),
        ("length", 85),
        ("length", True),
    ],
)
def test_invalid_embedding_metadata_is_rejected_before_loading_graph(checkpoint, field, value):
    """非法类型、形状和长度不能触发主干构造。"""
    checkpoint.metadata["embedding"][field] = value
    (checkpoint.ckpt / "text_encoder_lookup.json").write_text(json.dumps(checkpoint.metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        text.HybridTextEncoder(checkpoint.ckpt, backend="cuda")
    assert not checkpoint.runners


@pytest.mark.parametrize(
    "field, value",
    [
        ("version", 2),
        ("version", True),
        ("embedding", []),
        ("lookup_input_name", ""),
        ("lookup_input_name", 1),
        ("lookup_input_name", "input_ids"),
        ("lookup_input_name", "attention_mask"),
    ],
)
def test_invalid_lookup_metadata_is_rejected_before_loading_graph(checkpoint, field, value):
    """未知格式和会覆盖原始输入的名称不能进入运行时。"""
    checkpoint.metadata[field] = value
    (checkpoint.ckpt / "text_encoder_lookup.json").write_text(json.dumps(checkpoint.metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        text.HybridTextEncoder(checkpoint.ckpt, backend="cuda")
    assert not checkpoint.runners


@pytest.mark.parametrize("offset, shape", [(96, [7, 3]), (8, [8, 3]), (7, [2**63, 3])])
def test_mapping_must_fit_inside_the_external_file(checkpoint, offset, shape):
    """偏移及表大小组合不能越过实际文件尾部。"""
    checkpoint.metadata["embedding"].update(offset=offset, shape=shape, length=shape[0] * shape[1] * 4)
    (checkpoint.ckpt / "text_encoder_lookup.json").write_text(json.dumps(checkpoint.metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="文件边界"):
        text.HybridTextEncoder(checkpoint.ckpt, backend="cuda")
    assert not checkpoint.runners


@pytest.mark.parametrize("location", ["../outside.bin", "/outside.bin", r"C:\outside.bin", r"C:outside.bin", "weights"])
def test_embedding_location_must_be_a_relative_checkpoint_file(checkpoint, location):
    """绝对路径、目录和越界相对路径均在加载主干前被拒绝。"""
    (checkpoint.ckpt.parent / "outside.bin").write_bytes(checkpoint.table.tobytes())
    checkpoint.metadata["embedding"]["location"] = location
    (checkpoint.ckpt / "text_encoder_lookup.json").write_text(json.dumps(checkpoint.metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        text.HybridTextEncoder(checkpoint.ckpt, backend="cuda")
    assert not checkpoint.runners


@pytest.mark.parametrize("filename", ["weights/text.bin", "text_encoder_trunk.onnx", "text_encoder_lookup.json"])
def test_external_symlink_is_rejected(checkpoint, filename):
    """表、主干和元数据都不能借助符号链接读取检查点外部文件。"""
    path = checkpoint.ckpt / filename
    external = checkpoint.ckpt.parent / Path(filename).name
    external.write_bytes(path.read_bytes())
    path.unlink()
    try:
        path.symlink_to(external)
    except OSError as error:
        pytest.skip(f"当前平台不能创建符号链接：{error}")
    with pytest.raises(ValueError, match="检查点内部"):
        text.HybridTextEncoder(checkpoint.ckpt, backend="cuda")
    assert not checkpoint.runners


def test_runtime_does_not_import_onnx(checkpoint, monkeypatch):
    """常规运行时构造只消费元数据，不依赖离线图处理包 onnx。"""
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "onnx" or name.startswith("onnx."):
            raise AssertionError("运行时导入了离线依赖 onnx")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    encoder = text.HybridTextEncoder(checkpoint.ckpt, backend="cuda")
    encoder.close()


def test_cpu_ortvalue_shares_the_readonly_embedding_mapping(checkpoint):
    """只读 memmap 映射可在零拷贝下直接供 ORT OrtValue 视图共享。"""
    ort = pytest.importorskip("onnxruntime")
    table = np.memmap(checkpoint.ckpt / "weights/text.bin", dtype="<f4", mode="r", offset=7, shape=(7, 3))
    try:
        value = ort.OrtValue.ortvalue_from_numpy(table)
        viewed = value.numpy()
        assert np.shares_memory(table, viewed)
        assert value.data_ptr() == table.ctypes.data
        assert not table.flags.writeable
        np.testing.assert_array_equal(viewed, checkpoint.table)
        del viewed, value
    finally:
        table._mmap.close()
