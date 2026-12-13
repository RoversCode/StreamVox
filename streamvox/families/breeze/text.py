"""提供 Breeze TTS 2 零 ORT 查表壳的混合文本编码器与纯 CPU 回退编码器。"""

from __future__ import annotations

import json
import math
from pathlib import Path, PureWindowsPath
from typing import Literal, Mapping

import numpy as np

from ...backends.device import PrecisionPolicy
from ...backends.ort.graph_runner import OrtGraphRunner
from ...backends.ort.session import OrtSessionConfig, OrtSessionFactory


def _resolve_checkpoint_file(ckpt: Path, relative: object) -> Path:
    """将检查点内的相对路径安全解析为真实文件，拒绝绝对路径、盘符和符号链接越界。"""
    if (
        not isinstance(relative, str)
        or not relative
        or Path(relative).is_absolute()
        or PureWindowsPath(relative).anchor
    ):
        raise ValueError("Breeze 文本资产必须使用检查点内部的相对路径。")
    path = (ckpt / relative).resolve(strict=True)
    if not path.is_relative_to(ckpt) or not path.is_file():
        raise ValueError("Breeze 文本资产必须是检查点内部的文件。")
    return path


def _load_lookup_metadata(ckpt: Path) -> tuple[str, Path, int, int, tuple[int, int]]:
    """读取并校验 text_encoder_lookup.json，兼容原始 290 文件与合并后的单文件布局。"""
    metadata_path = _resolve_checkpoint_file(ckpt, "text_encoder_lookup.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or type(metadata.get("version")) is not int or metadata["version"] != 1:
        raise ValueError("Breeze 文本查表元数据版本无效。")

    embedding = metadata.get("embedding")
    if not isinstance(embedding, dict) or embedding.get("dtype") != "float32":
        raise ValueError("Breeze 文本嵌入表必须使用单精度浮点权重。")

    shape = embedding.get("shape")
    if not isinstance(shape, list) or len(shape) != 2 or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError("Breeze 文本嵌入表形状必须包含两个正整数。")

    offset, length = embedding.get("offset"), embedding.get("length")
    if type(offset) is not int or offset < 0:
        raise ValueError("Breeze 文本嵌入表偏移必须为非负整数。")
    if type(length) is not int or length != math.prod(shape) * 4:
        raise ValueError("Breeze 文本嵌入表字节长度与单精度形状不匹配。")

    table_path = _resolve_checkpoint_file(ckpt, embedding.get("location"))
    if offset + length > table_path.stat().st_size:
        raise ValueError("Breeze 文本嵌入表超出外部权重文件边界。")

    lookup_input_name = metadata.get("lookup_input_name")
    if (
        not isinstance(lookup_input_name, str)
        or not lookup_input_name
        or lookup_input_name in {"input_ids", "attention_mask"}
    ):
        raise ValueError("Breeze 文本查表输入名称无效。")
    return lookup_input_name, table_path, offset, length, (int(shape[0]), int(shape[1]))


class HybridTextEncoder:
    """通过零复制 memmap 直接查表，并在 CUDA 或 CPU 上执行拆分文本主干（支持 CUDA BF16 变体）。

    业务意图：
    1. 彻底移除旧版 ``text_encoder_lookup.onnx`` 的 CPU ORT 会话调度税，用 ``np.memmap`` 索引
       实现与 ONNX ``Gather(axis=0)`` 逐位一致的零拷贝查表；
    2. 在 ``backend="cuda"`` 且 ``PrecisionPolicy.NATIVE_BF16`` 下经由
       ``OrtSessionFactory.select_variant_path`` 自动启用 ``text_encoder_trunk.cuda_bf16.onnx``；
    3. 支持 ``backend="cpu"``，使跳过 4GB 重复 ``text_encoder.onnx`` 的 ``pack_breeze_weights``
       打包资产在纯 CPU 机器上无损运行；
    4. 冻结文本主干的同时，允许在查表输出处按 token ID 替换轻量自定义说话人软嵌入锚点。

    Args:
        ckpt_path: 包含 ``text_encoder_trunk.onnx`` 与 ``text_encoder_lookup.json`` 的检查点目录。
        backend: 文本主干执行后端（``cuda`` 或 ``cpu``）。
        device_id: 目标 CUDA 设备编号（仅 ``backend="cuda"`` 有效）。
        precision: 运行期精度门禁策略。
        use_tf32: CUDA EP 是否启用 TF32。
        intra_op_threads: CPU 模式下 ORT 算子内线程数，0 表示默认。
        variant_map: 可选变体路径映射（如 ``{"cuda_bf16": Path(...)}``）。
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        backend: Literal["cuda", "cpu"] = "cuda",
        device_id: int = 0,
        precision: PrecisionPolicy = PrecisionPolicy.LOSSLESS,
        use_tf32: bool = False,
        intra_op_threads: int = 0,
        variant_map: dict[str, Path] | None = None,
    ) -> None:
        if backend not in {"cuda", "cpu"}:
            raise ValueError("HybridTextEncoder 仅支持 cuda 或 cpu 后端。")
        self.backend = backend
        self.device_id = int(device_id) if backend == "cuda" else 0
        self._runner: OrtGraphRunner | None = None
        self._table: np.memmap | None = None
        self._lookup_input_name: str = ""
        self._soft_token_overrides: dict[int, np.ndarray] = {}
        self._closed = False

        ckpt = Path(ckpt_path).resolve(strict=True)
        if not ckpt.is_dir():
            raise ValueError("Breeze 文本检查点路径必须为目录。")

        base_trunk = _resolve_checkpoint_file(ckpt, "text_encoder_trunk.onnx")
        lookup_input_name, table_path, offset, _length, shape = _load_lookup_metadata(ckpt)
        self._lookup_input_name = lookup_input_name
        self.embed_dim = shape[1]
        self.vocab_size = shape[0]

        self.variant_path = OrtSessionFactory.select_variant_path(
            base_trunk,
            backend=backend,
            precision=precision,
            variant_map=variant_map,
        )
        self.uses_bf16 = backend == "cuda" and self.variant_path.name.endswith(".cuda_bf16.onnx")

        try:
            self._table = np.memmap(table_path, dtype="<f4", mode="r", offset=offset, shape=shape, order="C")
            config = OrtSessionConfig(
                backend=backend,
                device_id=self.device_id,
                intra_op_threads=1 if backend == "cuda" else int(intra_op_threads),
                inter_op_threads=1,
                allow_spinning=False,
                enable_mem_pattern=False,
                use_tf32=use_tf32 if backend == "cuda" else False,
            )
            self._runner = OrtGraphRunner(self.variant_path, config)
        except BaseException:
            self.close()
            raise

    @property
    def providers(self) -> tuple[str, ...]:
        """返回底层文本主干会话实际激活的 ExecutionProvider 列表。"""
        return () if self._runner is None else self._runner.providers

    def set_soft_token_overrides(self, overrides: Mapping[int, np.ndarray] | None) -> None:
        """设置或清空查表阶段的轻量说话人软嵌入覆盖（不修改只读嵌入表与冻结文本主干）。

        Args:
            overrides: token ID 到一维 ``float32`` 向量（长度等于 ``embed_dim``）的映射；为空时清除。
        """
        if not overrides:
            self._soft_token_overrides.clear()
            return
        validated: dict[int, np.ndarray] = {}
        for token_id, vector in overrides.items():
            vec = np.ascontiguousarray(vector, dtype=np.float32).reshape(-1)
            if vec.size != self.embed_dim:
                raise ValueError(
                    f"文本软嵌入维度不匹配：期望 {self.embed_dim}，实际为 {vec.size}。"
                )
            validated[int(token_id)] = vec
        self._soft_token_overrides = validated

    def run(self, feeds: dict[str, object]) -> dict[str, np.ndarray]:
        """通过 memmap 直接查表后在 CUDA 或 CPU 拆分文本主干计算上下文编码。

        Args:
            feeds: 包含 ``input_ids`` 与 ``attention_mask`` 的输入字典。

        Returns:
            包含主机连续 ``embeddings`` 的输出字典。
        """
        if self._closed or self._runner is None or self._table is None:
            raise RuntimeError("Breeze 混合文本编码器已关闭。")

        input_ids = np.asarray(feeds["input_ids"], dtype=np.int64)
        if input_ids.size and (int(input_ids.min()) < 0 or int(input_ids.max()) >= self.vocab_size):
            raise ValueError(f"文本 token ID 超出嵌入表范围 0..{self.vocab_size - 1}。")

        gathered = np.ascontiguousarray(self._table[input_ids], dtype=np.float32)
        if self._soft_token_overrides:
            for token_id, vector in self._soft_token_overrides.items():
                mask = input_ids == token_id
                if np.any(mask):
                    gathered[mask] = vector

        trunk_feeds: dict[str, object] = {
            "input_ids": input_ids,
            "attention_mask": np.ascontiguousarray(feeds["attention_mask"], dtype=np.int64),
            self._lookup_input_name: gathered,
        }
        outputs = self._runner.run(trunk_feeds, keep_outputs_on_device=False)
        return {name: np.asarray(value, dtype=np.float32) for name, value in outputs.items()}

    def close(self) -> None:
        """幂等释放文本主干会话与只读 memmap 文件句柄。"""
        if self._closed:
            return
        self._closed = True
        self._soft_token_overrides.clear()
        if self._runner is not None:
            self._runner.close()
            self._runner = None
        if self._table is not None:
            mmap_obj = getattr(self._table, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
            self._table = None


class CpuTextEncoder:
    """在低显存或纯 CPU 模式下执行完整 CPU ONNX 文本编码图。

    Args:
        ckpt_path: 包含 ``text_encoder.onnx`` 的检查点目录。
        intra_op_threads: CPU 算子内并行线程数，0 表示采用 ORT 默认值。
    """

    def __init__(self, ckpt_path: str | Path, *, intra_op_threads: int = 0) -> None:
        self.backend = "cpu"
        self.device_id = 0
        self.uses_bf16 = False
        self._closed = False
        ckpt = Path(ckpt_path).resolve(strict=True)
        self.variant_path = _resolve_checkpoint_file(ckpt, "text_encoder.onnx")
        config = OrtSessionConfig(
            backend="cpu",
            device_id=0,
            intra_op_threads=int(intra_op_threads),
            inter_op_threads=1,
            allow_spinning=False,
            enable_mem_pattern=False,
            use_tf32=False,
        )
        self._runner: OrtGraphRunner | None = OrtGraphRunner(self.variant_path, config)

    @property
    def providers(self) -> tuple[str, ...]:
        """返回底层 CPU 文本会话激活的 ExecutionProvider 列表。"""
        return () if self._runner is None else self._runner.providers

    def set_soft_token_overrides(self, overrides: Mapping[int, np.ndarray] | None) -> None:
        """纯 CPU 完整图不含独立查表入口，存在文本级软嵌入覆盖时显式报错防止静默忽略。"""
        if overrides:
            raise ValueError("CPU 完整文本编码图不支持 text_encoder 级软嵌入覆写，请改用 CUDA 混合文本路径或 backbone 软前缀。")

    def run(self, feeds: dict[str, object]) -> dict[str, np.ndarray]:
        """在 CPU 上执行完整文本编码并返回主机浮点嵌入。"""
        if self._closed or self._runner is None:
            raise RuntimeError("Breeze CPU 文本编码器已关闭。")
        outputs = self._runner.run(feeds, keep_outputs_on_device=False)
        return {name: np.asarray(value, dtype=np.float32) for name, value in outputs.items()}

    def close(self) -> None:
        """幂等释放 CPU 文本编码会话。"""
        if self._closed:
            return
        self._closed = True
        if self._runner is not None:
            self._runner.close()
            self._runner = None


__all__ = [
    "CpuTextEncoder",
    "HybridTextEncoder",
]
