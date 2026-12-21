"""管理 S2-Pro 只读 mmap 嵌入权重、单帧原地累加快路径与 Slow 子集输出头变体探测。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from ...assets.bfloat import open_table
from ...assets.safetensors_io import load_safetensors
from ...utils.log import logger


@dataclass(frozen=True, slots=True)
class SlowSubsetHeadVariant:
    """描述自动探测到的 Slow 4,097 行音频专属子集输出头变体。

    业务意图：
    ``tools/convert_assets/split_gguf_heads.py --target s2_pro_slow`` 离线产出的
    ``*_subset_head.gguf`` 将 155,776 词表裁剪为仅含 ``<|im_end|>`` 与 4,096 语义 token 的
    4,097 行 ``output.weight``（每步立省 ~412.6 MB 显存带宽且 100% 比特等价）；
    若同时提供外置浮点子集头权重文件，也支持交由 ``SubsetHeadProjector`` 投影。
    """

    gguf_path: Path
    row_indices: np.ndarray
    im_end_subset_index: int
    token_embd_path: Path | None = None
    external_head_path: Path | None = None


class S2ProAssets:
    """加载并持有 S2-Pro 静态 mmap 嵌入矩阵，提供无冗余分配的序列与单帧嵌入合成。

    Args:
        ckpt_root: 模型包下的 ``ckpt`` 目录路径。
        num_codebooks: 声学码本层数（默认 10）。
        external_text_embd_path: 当存在 ``*_subset_head_token_embd.safetensors`` 且缺少
            ``text_embeddings.npy`` 时，可选的外置文本嵌入文件路径。
    """

    def __init__(
        self,
        ckpt_root: str | Path,
        *,
        num_codebooks: int = 10,
        external_text_embd_path: Path | None = None,
    ) -> None:
        self.ckpt_root = Path(ckpt_root)
        self.num_codebooks = int(num_codebooks)
        embeddings_dir = self.ckpt_root / "embeddings"
        self.paths = {
            "text_embeddings": embeddings_dir / "text_embeddings.npy",
            "codebook_embeddings": embeddings_dir / "codebook_embeddings.npy",
            "fast_embeddings": embeddings_dir / "fast_embeddings.npy",
        }
        self.text_embeddings = self._load_text_embeddings(external_text_embd_path)
        self.codebook_embeddings = self._load_required_npy("codebook_embeddings")
        self.fast_embeddings = self._load_required_npy("fast_embeddings")

        self.codebook_size = int(self.fast_embeddings.shape[0])
        self.text_embedding_dim = int(self.text_embeddings.shape[1])
        self.fast_embedding_dim = int(self.fast_embeddings.shape[1])
        self.scale = float(math.sqrt(self.num_codebooks + 1))
        self._scale_f32 = np.float32(self.scale)
        # 预计算各层码本在拼合大表中的行偏移，避免单帧热路径重复构造偏移数组。
        self._codebook_offsets: tuple[int, ...] = tuple(
            index * self.codebook_size for index in range(self.num_codebooks)
        )
        logger.debug(
            "[S2-Pro Assets] 嵌入权重就绪: text=%s, codebook=%s, fast=%s",
            self.text_embeddings.shape,
            self.codebook_embeddings.shape,
            self.fast_embeddings.shape,
        )

    def _load_required_npy(self, name: str) -> np.ndarray:
        """以只读 mmap 方式加载静态 ``.npy`` 权重，避免冷启动整表复制。"""
        path = self.paths[name]
        if not path.is_file():
            raise FileNotFoundError(f"缺失 S2-Pro embedding 资产：{path}")
        return open_table(path)

    def _load_text_embeddings(self, external_path: Path | None) -> np.ndarray:
        """优先加载 ``text_embeddings.npy``，缺失时回退加载外置浮点 safetensors ``token_embd``。"""
        npy_path = self.paths["text_embeddings"]
        if npy_path.is_file():
            return open_table(npy_path)
        if external_path is None or not external_path.is_file():
            raise FileNotFoundError(f"缺失 S2-Pro embedding 资产：{npy_path}")

        tensors, metadata = load_safetensors(external_path, mmap=True)
        tensor = tensors.get("token_embd")
        if tensor is None:
            raise ValueError(f"外置嵌入文件缺少 token_embd 张量：{external_path}")
        if metadata.get("external_dtype") == "raw" or tensor.dtype not in (np.float32, np.float16):
            raise ValueError(
                f"外置 token_embd 为未反量化格式（dtype={tensor.dtype}），请保留 embeddings/text_embeddings.npy "
                "或使用 --external-dtype fp32/fp16 导出。"
            )
        return tensor

    def get_fast_embedding(self, code_id: int) -> np.ndarray:
        """按上一层离散码本编号查询 Fast AR 输入向量。

        Args:
            code_id: 范围在 ``[0, codebook_size)`` 内的码本索引。

        Returns:
            形状为 ``[fast_embedding_dim]`` 的只读嵌入视图。
        """
        return self.fast_embeddings[int(code_id)]

    def build_sequence_embeddings(
        self,
        values: np.ndarray,
        *,
        semantic_begin_id: int,
        semantic_end_id: int,
    ) -> np.ndarray:
        """将 ``(num_codebooks + 1, T)`` 输入矩阵批量转换为 Slow AR 输入嵌入。

        仅在命中的 semantic 位置查表并累加声学码本，跳过所有普通文本控制 token 的无效查表。

        Args:
            values: 形状为 ``(num_codebooks + 1, T)`` 的整型输入矩阵。
            semantic_begin_id: 语义 token 闭区间起点。
            semantic_end_id: 语义 token 闭区间终点。

        Returns:
            形状为 ``(T, text_embedding_dim)`` 的连续 ``float32`` 数组。
        """
        main = values[0]
        seq_len = int(main.shape[0])
        if seq_len == 0:
            return np.empty((0, self.text_embedding_dim), dtype=np.float32)

        x = np.array(self.text_embeddings[main], dtype=np.float32, copy=True)
        semantic_indices = np.flatnonzero((main >= semantic_begin_id) & (main <= semantic_end_id))
        if semantic_indices.size == 0:
            return np.ascontiguousarray(x, dtype=np.float32)

        # 只对真正属于语音帧的索引累加 10 层声学码本并除以 sqrt(num_codebooks + 1)。
        acc = x[semantic_indices]
        for cb_idx, offset in enumerate(self._codebook_offsets):
            code_ids = values[cb_idx + 1, semantic_indices] + offset
            acc += self.codebook_embeddings[code_ids]
        acc /= self._scale_f32
        x[semantic_indices] = acc
        return np.ascontiguousarray(x, dtype=np.float32)

    def build_step_embedding(
        self,
        semantic_token: int,
        codes: np.ndarray,
        *,
        semantic_begin_id: int,
        semantic_end_id: int,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """单帧 ``T=1`` 原地累加快路径：消除临时矩阵分配与掩码构造。

        Args:
            semantic_token: 当前帧的主语义 token ID。
            codes: 长度为 ``num_codebooks`` 的一维声学码本数组。
            semantic_begin_id: 语义 token 闭区间起点。
            semantic_end_id: 语义 token 闭区间终点。
            out: 可选复用输出缓冲，形状为 ``(1, text_embedding_dim)``、类型为 ``float32``。

        Returns:
            形状为 ``(1, text_embedding_dim)`` 的连续 ``float32`` 单帧嵌入。
        """
        buf = np.empty((1, self.text_embedding_dim), dtype=np.float32) if out is None else out
        row = buf[0]
        np.copyto(row, self.text_embeddings[int(semantic_token)], casting="unsafe")
        if semantic_begin_id <= int(semantic_token) <= semantic_end_id:
            for cb_idx, offset in enumerate(self._codebook_offsets):
                np.add(row, self.codebook_embeddings[int(codes[cb_idx]) + offset], out=row)
            np.divide(row, self._scale_f32, out=row)
        return buf


def discover_slow_subset_head(
    *,
    ckpt_root: Path,
    slow_filename: str,
    im_end_id: int,
    variants: Mapping[str, Path] | None = None,
) -> SlowSubsetHeadVariant | None:
    """自动探测本地模型目录中的 Slow ``*_subset_head`` 优化变体。

    Args:
        ckpt_root: 模型 ``ckpt`` 目录路径。
        slow_filename: 默认 Slow GGUF 文件名。
        im_end_id: 当前分词器中的 ``<|im_end|>`` token ID。
        variants: ``validate_local_bundle`` 返回的可选变体映射表。

    Returns:
        命中且映射文件完整有效时返回 ``SlowSubsetHeadVariant``，否则返回 ``None``。
    """
    base_slow = Path(ckpt_root) / slow_filename
    stem = base_slow.stem
    candidate_gguf = base_slow.with_name(f"{stem}_subset_head.gguf")
    if not candidate_gguf.is_file() and variants:
        candidate_gguf = next(
            (
                Path(path)
                for rel, path in variants.items()
                if rel.endswith("_subset_head.gguf") and Path(path).is_file()
            ),
            candidate_gguf,
        )
    if not candidate_gguf.is_file():
        return None

    map_path = candidate_gguf.with_name(f"{candidate_gguf.stem}_map.json")
    if not map_path.is_file():
        logger.warning("[s2-pro] 发现 %s 但缺少映射文件 %s，回退默认 Slow GGUF", candidate_gguf.name, map_path.name)
        return None

    try:
        payload = json.loads(map_path.read_text(encoding="utf-8"))
        raw_indices = payload.get("row_indices")
        if not isinstance(raw_indices, list) or not raw_indices:
            return None
        row_indices = np.asarray([int(item) for item in raw_indices], dtype=np.int64)
        matches = np.flatnonzero(row_indices == int(im_end_id))
        if matches.size == 0:
            logger.warning("[s2-pro] %s 缺少 <|im_end|> 映射，回退默认 Slow GGUF", map_path.name)
            return None
    except Exception as exc:
        logger.warning("[s2-pro] 解析 %s 失败（%s），回退默认 Slow GGUF", map_path.name, exc)
        return None

    token_embd_path = candidate_gguf.with_name(f"{candidate_gguf.stem}_token_embd.safetensors")
    external_head_path = candidate_gguf.with_name(f"{candidate_gguf.stem}_head.safetensors")
    return SlowSubsetHeadVariant(
        gguf_path=candidate_gguf,
        row_indices=row_indices,
        im_end_subset_index=int(matches[0]),
        token_embd_path=token_embd_path if token_embd_path.is_file() else None,
        external_head_path=external_head_path if external_head_path.is_file() else None,
    )


__all__ = [
    "S2ProAssets",
    "SlowSubsetHeadVariant",
    "discover_slow_subset_head",
]
