"""管理 Qwen3 静态嵌入权重、1.7B 预转置投影、拆头权重加载与 CPU ONNX 编码器。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from ...assets.bfloat import open_table

from ...assets.safetensors_io import load_safetensors
from ...backends.core_native import GGML_Q8_0_BLOCK_BYTES, GGML_Q8_0_BLOCK_SIZE
from ...backends.ort.session import OrtSessionConfig, OrtSessionFactory
from ...stages.gpu_ops import GpuLinearOps
from ...utils.log import logger
from ...utils.mel import MelExtractor
from .spec import SPECIAL_TOKENS

NUM_CODEBOOKS = 16
SPLIT_HEAD_COUNT = 15
CODEBOOK_VOCAB_SIZE = 2048


@dataclass(frozen=True, slots=True)
class PredictorSplitHeadAssets:
    """封装离线切出的 Qwen3 Predictor ``*_split_heads`` 变体路径与外置头权重。

    Args:
        slim_gguf_path: 瘦身 ``vocab_size=1`` GGUF 路径。
        safetensors_path: 外置 15 组位置输出头 Safetensors 路径。
        head_weights: FP32 拆头权重矩阵元组；启用原始 Q8_0 直算模式时为空元组。
        q8_0_head_weights: 可选原始 GGML Q8_0 拆头字节块元组，供 ``streamvox_core`` 零展开直算。
        hidden_dim: 拆头输入隐藏维度。
        head_vocab_size: 单个拆头输出词表大小。
    """

    slim_gguf_path: Path
    safetensors_path: Path
    head_weights: tuple[np.ndarray, ...]
    q8_0_head_weights: tuple[np.ndarray, ...] | None = None
    hidden_dim: int | None = None
    head_vocab_size: int | None = None


def _dequantize_split_head_tensor(raw_tensor: np.ndarray, *, external_dtype: str, ggml_type_name: str) -> np.ndarray:
    """将外置 ``head_i`` 权重转换为连续 ``float32`` 矩阵，兼容 ``raw`` 原始 GGML 块与 fp16/fp32。"""
    if external_dtype != "raw":
        return np.ascontiguousarray(raw_tensor, dtype=np.float32)

    import gguf
    import gguf.quants

    tensor_type = gguf.GGMLQuantizationType[ggml_type_name]
    if tensor_type == gguf.GGMLQuantizationType.F32:
        return np.ascontiguousarray(raw_tensor, dtype=np.float32)
    if tensor_type == gguf.GGMLQuantizationType.F16:
        return np.ascontiguousarray(raw_tensor.astype(np.float32))
    dequantized = gguf.quants.dequantize(raw_tensor, tensor_type)
    return np.ascontiguousarray(dequantized, dtype=np.float32)


def _load_raw_q8_0_split_heads(
    tensors: Mapping[str, np.ndarray],
    meta: Mapping[str, str],
    *,
    head_count: int,
    st_path: Path,
) -> tuple[tuple[np.ndarray, ...], int, int] | None:
    """保留原始 GGML Q8_0 拆头字节块并校验块对齐，避免在启用 ``streamvox_core`` 时做 FP32 展开。"""
    raw_heads: list[np.ndarray] = []
    hidden_dim: int | None = int(meta["n_embd"]) if "n_embd" in meta else None
    head_vocab: int | None = None

    for idx in range(head_count):
        key = f"head_{idx}"
        if key not in tensors:
            logger.warning("[qwen3] 拆头权重缺少 %s，回退至标准 Predictor GGUF：%s", key, st_path)
            return None
        raw = np.ascontiguousarray(tensors[key], dtype=np.uint8)
        if raw.ndim != 2 or raw.shape[0] <= 0 or raw.shape[1] <= 0:
            logger.warning("[qwen3] 原始 Q8_0 拆头 %s 形状非法 %s，回退至标准 Predictor GGUF。", key, raw.shape)
            return None
        cur_vocab, row_bytes = int(raw.shape[0]), int(raw.shape[1])
        if hidden_dim is None:
            if row_bytes % GGML_Q8_0_BLOCK_BYTES != 0:
                logger.warning("[qwen3] 原始 Q8_0 拆头 %s 行宽 %d 不对齐，回退标准路径。", key, row_bytes)
                return None
            hidden_dim = (row_bytes // GGML_Q8_0_BLOCK_BYTES) * GGML_Q8_0_BLOCK_SIZE
        expected_row_bytes = (hidden_dim // GGML_Q8_0_BLOCK_SIZE) * GGML_Q8_0_BLOCK_BYTES
        if hidden_dim <= 0 or hidden_dim % GGML_Q8_0_BLOCK_SIZE != 0 or row_bytes != expected_row_bytes:
            logger.warning("[qwen3] 原始 Q8_0 拆头 %s 块布局与 hidden_dim=%d 不匹配。", key, hidden_dim)
            return None
        if head_vocab is None:
            head_vocab = cur_vocab
        elif cur_vocab != head_vocab:
            logger.warning("[qwen3] 原始 Q8_0 拆头 %s 词表数 %d 与首头 %d 不一致。", key, cur_vocab, head_vocab)
            return None
        raw_heads.append(raw)

    if not raw_heads or hidden_dim is None or head_vocab is None:
        return None
    return tuple(raw_heads), hidden_dim, head_vocab


def discover_predictor_split_heads(
    predictor_gguf_path: Path,
    *,
    variants: Mapping[str, Path] | None = None,
    preserve_raw_q8_0: bool = False,
) -> PredictorSplitHeadAssets | None:
    """自动探测同目录或模型变体索引中的 ``*_split_heads`` 精简 Predictor 变体。

    业务意图：
    若本地模型包已经通过离线拆头工具生成 ``<stem>_split_heads.gguf``（``vocab_size=1``）与
    ``<stem>_split_heads.safetensors``（15×2,048 外置头），则自动启用零废算拆头路径；
    命中 ``streamvox_core`` 且外置头为原始 Q8_0 块时可透传 ``preserve_raw_q8_0=True`` 保留原始字节；
    存量包缺失该变体时静默返回 None，由调用方自动回退至 2,048 切片采样路径。

    Args:
        predictor_gguf_path: 原始 30,720 词表 Predictor GGUF 路径。
        variants: ``validate_local_bundle`` 返回的可选变体映射。
        preserve_raw_q8_0: 为 True 且外置权重为 ``raw`` + ``Q8_0`` 时保留原始量化块字节供原生 GEMV 直算。

    Returns:
        检测到完整配对资产时返回 ``PredictorSplitHeadAssets``，否则返回 None。
    """
    base = Path(predictor_gguf_path).resolve()
    slim_name = f"{base.stem}_split_heads.gguf"
    st_name = f"{base.stem}_split_heads.safetensors"

    slim_path = base.with_name(slim_name)
    st_path = base.with_name(st_name)

    if variants:
        for candidate in variants.values():
            if candidate.name == slim_name and candidate.is_file():
                slim_path = candidate
            elif candidate.name == st_name and candidate.is_file():
                st_path = candidate

    if not slim_path.is_file() or not st_path.is_file():
        return None

    tensors, meta = load_safetensors(st_path, mmap=False)
    head_count = int(meta.get("head_count", str(SPLIT_HEAD_COUNT)))
    external_dtype = str(meta.get("external_dtype", "fp32")).strip().lower()
    ggml_type_name = str(meta.get("output_ggml_type", "F32")).strip()

    # 仅在启用原生核心且源格式为原始 Q8_0 块时跳过反量化，直接保留字节给 SplitHeadProjector.from_q8_0。
    if preserve_raw_q8_0 and external_dtype == "raw" and ggml_type_name.upper() == "Q8_0":
        raw_loaded = _load_raw_q8_0_split_heads(tensors, meta, head_count=head_count, st_path=st_path)
        if raw_loaded is None:
            return None
        raw_heads, hidden_dim, head_vocab = raw_loaded
        logger.info(
            "[qwen3] 命中 Predictor 离线拆头变体：%s（%d×%d 外置头，格式=raw/Q8_0 原生直算）",
            slim_path.name,
            len(raw_heads),
            head_vocab,
        )
        return PredictorSplitHeadAssets(
            slim_gguf_path=slim_path,
            safetensors_path=st_path,
            head_weights=(),
            q8_0_head_weights=raw_heads,
            hidden_dim=hidden_dim,
            head_vocab_size=head_vocab,
        )

    weights: list[np.ndarray] = []
    for idx in range(head_count):
        key = f"head_{idx}"
        if key not in tensors:
            logger.warning("[qwen3] 拆头权重缺少 %s，回退至标准 Predictor GGUF：%s", key, st_path)
            return None
        weight = _dequantize_split_head_tensor(
            tensors[key],
            external_dtype=external_dtype,
            ggml_type_name=ggml_type_name,
        )
        if weight.ndim != 2 or weight.shape[0] <= 0 or weight.shape[1] <= 0:
            logger.warning("[qwen3] 拆头权重 %s 形状非法 %s，回退至标准 Predictor GGUF。", key, weight.shape)
            return None
        weights.append(weight)

    logger.info(
        "[qwen3] 命中 Predictor 离线拆头变体：%s（%d×%d 外置头，格式=%s）",
        slim_path.name,
        len(weights),
        weights[0].shape[0],
        external_dtype,
    )
    return PredictorSplitHeadAssets(
        slim_gguf_path=slim_path,
        safetensors_path=st_path,
        head_weights=tuple(weights),
        hidden_dim=int(weights[0].shape[1]),
        head_vocab_size=int(weights[0].shape[0]),
    )


class Qwen3Assets:
    """加载并托管 Qwen3 文本嵌入表、16 路 Codec 嵌入表与可选 1.7B 预转置投影矩阵。

    性能优化：
    1. 大体积 ``text_embedding_projected.npy`` 保持只读 memmap 零拷贝加载；
    2. 1.7B ``proj_weight`` 在初始化期一次性预转置为 C 连续 ``float32`` 矩阵（或注册进
       ``GpuLinearOps``），彻底消除每帧 ``master_hidden @ proj_weight.T`` 的非连续转置税；
    3. 提供全向量化 ``sum_codec_embeddings_seq``，消除 ``icl=True`` 下 ``16×T`` Python 嵌套循环。

    Args:
        core_model_dir: ``ckpt/clone_0.6B`` 或 ``ckpt/clone_1.7B`` 目录路径。
        gpu_ops: 可选共享线性层执行器，用于在 1.7B 下托管 ``master_proj``。
    """

    def __init__(self, core_model_dir: Path, *, gpu_ops: GpuLinearOps | None = None, precomputed: bool = False, fused_predictor: Path | None = None) -> None:
        self.core_model_dir = Path(core_model_dir)
        self._precomputed = precomputed
        self._gpu_ops = gpu_ops
        emb_dir = self.core_model_dir / "embeddings"

        text_table_path = emb_dir / "text_embedding_projected.npy"
        if not text_table_path.is_file():
            raise FileNotFoundError(f"缺失 Qwen3 核心文本嵌入资产：{text_table_path}")

        self.text_table: np.ndarray = np.load(text_table_path, mmap_mode="r")
        if self.text_table.ndim != 2 or self.text_table.shape[0] <= SPECIAL_TOKENS["TTS_EOS"]:
            raise ValueError(f"text_embedding_projected.npy 形状非法：{self.text_table.shape}")

        self.hidden_dim: int = int(self.text_table.shape[1])
        self.tts_pad: np.ndarray = np.ascontiguousarray(self.text_table[SPECIAL_TOKENS["TTS_PAD"]], dtype=np.float32)
        self.tts_bos: np.ndarray = np.ascontiguousarray(self.text_table[SPECIAL_TOKENS["TTS_BOS"]], dtype=np.float32)
        self.tts_eos: np.ndarray = np.ascontiguousarray(self.text_table[SPECIAL_TOKENS["TTS_EOS"]], dtype=np.float32)

        self._proj_weight_t: np.ndarray | None = None
        self._proj_bias: np.ndarray | None = None
        self._has_proj: bool = False
        self._load_projection(emb_dir)

        self.emb_tables: tuple[np.ndarray, ...] = ()
        self.emb_tables_1024: tuple[np.ndarray, ...] = ()
        self._load_codec_tables(emb_dir, fused_predictor)
        self.predictor_dim: int = int(self.emb_tables_1024[0].shape[1])
        self._closed = False

    def _load_projection(self, emb_dir: Path) -> None:
        """按需加载 1.7B 的 2048 -> 1024 投影权重并预转置为连续布局。"""
        proj_w_path = emb_dir / "proj_weight.npy"
        proj_b_path = emb_dir / "proj_bias.npy"
        if self._precomputed:
            if self.hidden_dim == 2048:
                self._proj_weight_t = open_table(emb_dir / "proj_weight_t.npy", shape=(2048,1024))
                self._proj_bias = np.load(proj_b_path, mmap_mode="r", allow_pickle=False)
                self._has_proj = True
            return
        if not (proj_w_path.is_file() and proj_b_path.is_file()):
            return

        weight = np.asarray(np.load(proj_w_path, mmap_mode="r"), dtype=np.float32)
        bias = np.ascontiguousarray(np.load(proj_b_path, mmap_mode="r"), dtype=np.float32).reshape(-1)
        if weight.ndim != 2 or weight.shape[0] != bias.size:
            raise ValueError(f"Qwen3 投影权重与偏置形状不匹配：weight={weight.shape}, bias={bias.shape}")

        self._has_proj = True
        self._proj_weight_t = np.ascontiguousarray(weight.T, dtype=np.float32)
        self._proj_bias = bias
        if self._gpu_ops is not None:
            self._gpu_ops.register_linear("qwen3_master_proj", weight, bias=bias)

    def _load_codec_tables(self, emb_dir: Path, fused_predictor: Path | None = None) -> None:
        """加载 16 路 Codec 嵌入表，并在 1.7B 模式下一次性预投影至 Predictor 维度。"""
        raw_tables: list[np.ndarray] = []
        proj_tables: list[np.ndarray] = []
        mapped = None
        if fused_predictor is not None and self._has_proj:
            from ...backends.apple.qwen_depth import embedding_views
            mapped = embedding_views(fused_predictor)
        for idx in range(NUM_CODEBOOKS):
            table_path = emb_dir / f"codec_embedding_{idx}.npy"
            if not table_path.is_file():
                raise FileNotFoundError(f"缺失第 {idx} 路 Qwen3 Codec 嵌入表：{table_path}")
            if self._precomputed:
                table = open_table(table_path)
                raw_tables.append(table)
                if mapped is not None and idx>0:
                    projected = mapped[idx-1]
                else:
                    projected = open_table(emb_dir / f"predictor_embedding_{idx}.npy") if self._has_proj else table
                proj_tables.append(projected)
                continue
            loaded = np.load(table_path, mmap_mode="r")
            table = loaded if loaded.dtype == np.float32 else np.ascontiguousarray(loaded, dtype=np.float32)
            raw_tables.append(table)
            if self._has_proj:
                assert self._proj_weight_t is not None and self._proj_bias is not None
                projected = np.ascontiguousarray(
                    np.matmul(np.asarray(table, dtype=np.float32), self._proj_weight_t) + self._proj_bias,
                    dtype=np.float32,
                )
                proj_tables.append(projected)
            else:
                proj_tables.append(table)

        self.emb_tables = tuple(raw_tables)
        self.emb_tables_1024 = tuple(proj_tables)

    @property
    def has_projection(self) -> bool:
        """返回当前模型规格是否包含 Talker -> Predictor 降维投影层（1.7B 为 True）。"""
        return self._has_proj

    @property
    def num_codebooks(self) -> int:
        """返回已加载的音频码本路数（标准 Qwen3 为 16）。"""
        return len(self.emb_tables)

    def project_master_hidden(self, master_hidden: np.ndarray) -> np.ndarray:
        """将 Talker 输出隐藏态投影至 Predictor 输入维度（0.6B 零拷贝直通，1.7B 走预转置 GEMV）。

        Args:
            master_hidden: 一维隐藏态向量，长度为 ``hidden_dim``。

        Returns:
            连续 ``float32`` 向量，长度为 ``predictor_dim``。
        """
        vec = np.asarray(master_hidden, dtype=np.float32).reshape(-1)
        if not self._has_proj:
            return vec
        if self._gpu_ops is not None and self._gpu_ops.has_linear("qwen3_master_proj"):
            return self._gpu_ops.linear("qwen3_master_proj", vec)
        assert self._proj_weight_t is not None and self._proj_bias is not None
        return np.ascontiguousarray(np.matmul(vec, self._proj_weight_t) + self._proj_bias, dtype=np.float32)

    def get_text_embeddings(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        """批量查表返回文本 token 嵌入矩阵 ``[N, hidden_dim]``。"""
        idx = np.asarray(token_ids, dtype=np.intp)
        return np.ascontiguousarray(self.text_table[idx], dtype=np.float32)

    def get_codec_embedding(self, codebook_idx: int, code: int) -> np.ndarray:
        """获取指定码本在 Talker 维度的单步嵌入向量（不额外拷贝）。"""
        return self.emb_tables[codebook_idx][int(code)]

    def get_codec_embedding_1024(self, codebook_idx: int, code: int) -> np.ndarray:
        """获取指定码本在 Predictor 维度的单步预投影嵌入向量（不额外拷贝）。"""
        return self.emb_tables_1024[codebook_idx][int(code)]

    def sum_codec_embeddings_seq(self, codes: np.ndarray) -> np.ndarray:
        """将多帧 16 路音频码本向量化查表并按帧求和，替代逐帧逐层 Python 嵌套循环。

        Args:
            codes: 形状为 ``[T, num_codebooks]`` 的整数码本矩阵。

        Returns:
            形状为 ``[T, hidden_dim]`` 的连续 ``float32`` 累加嵌入矩阵。
        """
        arr = np.asarray(codes, dtype=np.intp)
        if arr.ndim != 2 or arr.shape[1] != self.num_codebooks:
            raise ValueError(f"codes 形状必须为 [T, {self.num_codebooks}]，实际为 {arr.shape}。")
        seq_len = int(arr.shape[0])
        if seq_len == 0:
            return np.empty((0, self.hidden_dim), dtype=np.float32)

        # 16 次向量化整列查表与原地累加，将 O(16*T) Python 调度压缩为常数 16 次 C 级操作。
        summed = np.zeros((seq_len, self.hidden_dim), dtype=np.float32)
        for q_idx, table in enumerate(self.emb_tables):
            summed += table[arr[:, q_idx]]
        return summed

    def close(self) -> None:
        """幂等释放所有只读 ``np.memmap`` 底层文件映射，避免 Windows 下卸载模型目录触发 ``WinError 32``。"""
        if self._closed:
            return
        self._closed = True
        candidates = (self.text_table, *self.emb_tables, *self.emb_tables_1024)
        closed_ids: set[int] = set()
        for arr in candidates:
            mmap_handle = getattr(arr, "_mmap", None)
            if mmap_handle is None or id(mmap_handle) in closed_ids:
                continue
            closed_ids.add(id(mmap_handle))
            try:
                mmap_handle.close()
            except Exception:
                pass
        self.emb_tables = ()
        self.emb_tables_1024 = ()
        self._proj_weight_t = None
        self._proj_bias = None


class Qwen3CodecEncoder:
    """Qwen3 参考音频 Codec 编码器（固定 CPU ONNX 会话，仅在 ``create_voice`` 冷路径运行）。"""

    def __init__(self, onnx_path: Path, *, intra_op_threads: int = 0) -> None:
        self._path = Path(onnx_path)
        if not self._path.is_file():
            raise FileNotFoundError(f"缺失 CodecEncoder ONNX 模型：{self._path}")
        config = OrtSessionConfig(
            backend="cpu",
            intra_op_threads=intra_op_threads,
            inter_op_threads=1,
            allow_spinning=False,
        )
        self._session: object | None = OrtSessionFactory.create(self._path, config)
        inputs = self._session.get_inputs()  # type: ignore[attr-defined]
        self.dtype = np.float16 if "float16" in str(inputs[0].type) else np.float32
        self.providers: tuple[str, ...] = tuple(str(p) for p in self._session.get_providers())  # type: ignore[attr-defined]
        self._closed = False

    def encode(self, wav: np.ndarray) -> np.ndarray:
        """将 24kHz 单声道参考音频编码为 ``[T, 16]`` 整数码本矩阵。

        Args:
            wav: 单声道 ``float32`` 波形数组。

        Returns:
            形状为 ``[T, 16]`` 的连续 ``int64`` 码本数组。
        """
        if self._closed or self._session is None:
            raise RuntimeError("Qwen3CodecEncoder 已关闭。")
        feed_wav = np.ascontiguousarray(wav, dtype=self.dtype).reshape(1, -1)
        outputs = self._session.run(["audio_codes"], {"input_values": feed_wav})  # type: ignore[attr-defined]
        return np.ascontiguousarray(outputs[0][0], dtype=np.int64)

    def close(self) -> None:
        """幂等释放 ONNX 会话引用。"""
        if self._closed:
            return
        self._closed = True
        self._session = None


class Qwen3SpeakerEncoder:
    """Qwen3 说话人声纹编码器（固定 CPU ONNX 会话 + 纯 NumPy/SciPy MelExtractor）。"""

    def __init__(self, onnx_path: Path, *, sample_rate: int = 24000, intra_op_threads: int = 0) -> None:
        self._path = Path(onnx_path)
        if not self._path.is_file():
            raise FileNotFoundError(f"缺失 SpeakerEncoder ONNX 模型：{self._path}")
        config = OrtSessionConfig(
            backend="cpu",
            intra_op_threads=intra_op_threads,
            inter_op_threads=1,
            allow_spinning=False,
        )
        self._session: object | None = OrtSessionFactory.create(self._path, config)
        inputs = self._session.get_inputs()  # type: ignore[attr-defined]
        self.dtype = np.float16 if "float16" in str(inputs[0].type) else np.float32
        self.providers: tuple[str, ...] = tuple(str(p) for p in self._session.get_providers())  # type: ignore[attr-defined]
        self._mel = MelExtractor(sr=sample_rate, n_fft=1024, hop_length=256, n_mels=128, fmin=0.0, fmax=12000.0)
        self._closed = False

    def encode(self, wav: np.ndarray) -> np.ndarray:
        """从 24kHz 单声道参考音频提取连续 ``float32`` 说话人声纹嵌入。

        Args:
            wav: 单声道 ``float32`` 波形数组。

        Returns:
            一维 ``float32`` 说话人嵌入向量（0.6B 为 1024 维，1.7B 为 2048 维）。
        """
        if self._closed or self._session is None:
            raise RuntimeError("Qwen3SpeakerEncoder 已关闭。")
        mels = self._mel.extract(np.ascontiguousarray(wav, dtype=np.float32).reshape(-1))
        mels_input = np.ascontiguousarray(mels[np.newaxis, ...], dtype=self.dtype)
        outputs = self._session.run(["spk_emb"], {"mels": mels_input})  # type: ignore[attr-defined]
        return np.ascontiguousarray(outputs[0][0], dtype=np.float32)

    def close(self) -> None:
        """幂等释放 ONNX 会话引用。"""
        if self._closed:
            return
        self._closed = True
        self._session = None


__all__ = [
    "CODEBOOK_VOCAB_SIZE",
    "NUM_CODEBOOKS",
    "PredictorSplitHeadAssets",
    "Qwen3Assets",
    "Qwen3CodecEncoder",
    "Qwen3SpeakerEncoder",
    "SPLIT_HEAD_COUNT",
    "discover_predictor_split_heads",
]
