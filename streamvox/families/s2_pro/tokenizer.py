"""S2-Pro 推理侧纯 tokenizers 词表适配器，零 transformers/torch 依赖。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer

from ...utils.log import logger

SEMANTIC_TOKEN_TEMPLATE = "<|semantic:{i}|>"
SPECIAL_TOKEN_CONFIG_KEYS: tuple[str, ...] = (
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "additional_special_tokens",
    "extra_special_tokens",
)


def _resolve_tokenizer_json_path(candidate: Path) -> Path | None:
    """将目录或文件路径解析为可直接加载的 ``tokenizer.json`` 路径。"""
    if candidate.is_dir():
        tokenizer_json_path = candidate / "tokenizer.json"
        return tokenizer_json_path if tokenizer_json_path.is_file() else None
    if candidate.is_file():
        return candidate
    return None


def _append_config_token(tokens: list[str], token_payload: object) -> None:
    """递归提取 ``tokenizer_config.json`` 字段中的特殊 token 字符串。"""
    if isinstance(token_payload, str):
        tokens.append(token_payload)
        return
    if isinstance(token_payload, dict):
        content = token_payload.get("content")
        if isinstance(content, str):
            tokens.append(content)
        return
    if isinstance(token_payload, list):
        for item in token_payload:
            _append_config_token(tokens, item)


def _load_config_special_tokens(tokenizer_json_path: Path) -> list[str]:
    """读取同目录 ``tokenizer_config.json`` 中声明的全部特殊 token（去重保序）。"""
    config_path = tokenizer_json_path.with_name("tokenizer_config.json")
    if not config_path.is_file():
        return []

    config = json.loads(config_path.read_text(encoding="utf-8"))
    collected: list[str] = []
    for key in SPECIAL_TOKEN_CONFIG_KEYS:
        _append_config_token(collected, config.get(key))

    added_decoder = config.get("added_tokens_decoder")
    if isinstance(added_decoder, dict):
        for payload in added_decoder.values():
            _append_config_token(collected, payload)

    seen: set[str] = set()
    unique: list[str] = []
    for token in collected:
        if token in seen:
            continue
        seen.add(token)
        unique.append(token)
    return unique


def _validate_config_special_tokens(tokenizer: Tokenizer, tokenizer_json_path: Path) -> None:
    """校验 ``tokenizer_config.json`` 声明的特殊 token 均已被 ``tokenizer.json`` 完整收录。"""
    config_tokens = _load_config_special_tokens(tokenizer_json_path)
    missing = [token for token in config_tokens if tokenizer.token_to_id(token) is None]
    if missing:
        preview = ", ".join(missing[:20])
        raise RuntimeError(f"tokenizer_config.json 中的特殊 token 未写入 tokenizer.json：{preview}")


@dataclass
class InferenceTokenizer:
    """S2-Pro 推理侧分词器适配器，直接基于 ``tokenizers.Tokenizer`` 执行编解码。

    Args:
        model_path: 首选分词器路径，可为 ``tokenizer.json`` 文件或其所在目录。
        fallback_model_path: 首选路径不可用时的备用分词器路径。
    """

    model_path: str
    fallback_model_path: str | None = None

    def __post_init__(self) -> None:
        """加载分词器资产并预计算 ``<|semantic:0..4095|>`` 连续 ID 闭区间。

        Raises:
            RuntimeError: 所有候选路径均无法加载或词表缺少语义 token 时抛出。
        """
        candidates = [Path(self.model_path)]
        if self.fallback_model_path is not None:
            candidates.append(Path(self.fallback_model_path))

        self._tokenizer: Tokenizer | None = None
        self.tokenizer_path: Path | None = None
        last_error: Exception | None = None

        for candidate in candidates:
            json_path = _resolve_tokenizer_json_path(candidate)
            if json_path is None:
                continue
            try:
                loaded = Tokenizer.from_file(str(json_path))
                _validate_config_special_tokens(loaded, json_path)
                self._tokenizer = loaded
                self.tokenizer_path = json_path
                break
            except Exception as exc:
                last_error = exc
                self._tokenizer = None
                self.tokenizer_path = None
                logger.warning("[s2-pro] 无法从 %s 加载 tokenizer.json：%s", candidate, exc)

        if self._tokenizer is None:
            tried = ", ".join(str(path) for path in candidates)
            if last_error is not None:
                raise RuntimeError(f"无法从候选路径加载 tokenizer.json：{tried}（最后错误：{last_error}）") from last_error
            raise RuntimeError(f"无法从候选路径加载 tokenizer.json：{tried}")

        # 语义 token 在 S2-Pro 词表中连续排布，启动期缓存闭区间供热路径切片与偏移映射复用。
        semantic_ids: list[int] = []
        for idx in range(4096):
            tid = self.token_id(SEMANTIC_TOKEN_TEMPLATE.format(i=idx))
            if tid >= 0:
                semantic_ids.append(tid)
        if not semantic_ids:
            raise RuntimeError("S2-Pro 分词器词表中未找到任何 semantic token。")

        self.semantic_begin_id = min(semantic_ids)
        self.semantic_end_id = max(semantic_ids)
        logger.info("[s2-pro] Tokenizer 加载完成（semantic=%d..%d）", self.semantic_begin_id, self.semantic_end_id)

    @property
    def vocab_size(self) -> int:
        """返回包含新增特殊 token 在内的完整词表大小。"""
        return self._require_tokenizer().get_vocab_size(with_added_tokens=True)

    def encode(self, text: str) -> list[int]:
        """将文本编码为 token ID 列表（不自动追加模板首尾特殊 token）。

        Args:
            text: 待编码文本，可包含 ``<|im_start|>``、``<|speaker:0|>`` 等显式控制 token。

        Returns:
            整型 token ID 列表。
        """
        return self._require_tokenizer().encode(text, add_special_tokens=False).ids

    def decode(self, tokens: Iterable[int]) -> str:
        """将 token ID 序列还原为文本，原样保留特殊 token。

        Args:
            tokens: 整数 token ID 序列。

        Returns:
            还原后的字符串。
        """
        return self._require_tokenizer().decode(list(tokens), skip_special_tokens=False)

    def token_id(self, token: str) -> int:
        """查询单个 token 在词表中的编号。

        Args:
            token: 目标 token 字符串。

        Returns:
            存在时返回非负整数编号；不存在时返回 ``-1``。
        """
        tid = self._require_tokenizer().token_to_id(token)
        return -1 if tid is None else int(tid)

    def _require_tokenizer(self) -> Tokenizer:
        """卫语句校验底层分词器已完成初始化。"""
        if self._tokenizer is None:
            raise RuntimeError("InferenceTokenizer 尚未初始化。")
        return self._tokenizer


__all__ = [
    "InferenceTokenizer",
    "SEMANTIC_TOKEN_TEMPLATE",
    "SPECIAL_TOKEN_CONFIG_KEYS",
]
