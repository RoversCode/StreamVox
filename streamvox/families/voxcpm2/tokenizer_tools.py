"""提供独立的 VoxCPM2 分词器封装，保留中文多字词拆字语义。"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer


class CharTokenizerWrapper:
    """将纯中文多字词 token 拆分为单字 token 的 VoxCPM2 分词器封装。

    业务意图：
    VoxCPM2 要求中文多字词在进入文本-音频混合编排前拆为单字粒度，以与上游训练分布一致。

    Args:
        base_tokenizer: 已加载的底层 ``tokenizers.Tokenizer`` 实例。
    """

    def __init__(self, base_tokenizer: Tokenizer) -> None:
        self.tokenizer = base_tokenizer
        self.vocab = self.tokenizer.get_vocab()
        self.multichar_tokens = {
            token
            for token in self.vocab
            if len(token) >= 2 and all("\u4e00" <= ch <= "\u9fff" for ch in token)
        }

    def tokenize(self, text: str, **kwargs: object) -> list[str]:
        """对输入文本执行分词，并将纯中文多字词拆回单字列表。

        Args:
            text: 待分词字符串。
            **kwargs: 可选透传参数（支持 ``add_special_tokens``）。

        Returns:
            拆分后的 token 字符串列表。

        Raises:
            TypeError: ``text`` 不是字符串时抛出。
        """
        if not isinstance(text, str):
            raise TypeError(f"expected string input, got {type(text)}")
        add_special = bool(kwargs.get("add_special_tokens", False))
        tokens = self.tokenizer.encode(text, add_special_tokens=add_special).tokens
        processed: list[str] = []
        for token in tokens:
            clean_token = token.replace("▁", "")
            if clean_token in self.multichar_tokens:
                processed.extend(list(clean_token))
            else:
                processed.append(token)
        return processed

    def __call__(self, text: str, **kwargs: object) -> list[int]:
        """执行分词并将每个 token 映射为词表整数 ID。

        Args:
            text: 待编码文本。
            **kwargs: 透传给 ``tokenize`` 的可选参数。

        Returns:
            与输入文本对应的 token ID 列表。

        Raises:
            ValueError: 拆分后的 token 无法在词表中查到 ID 时抛出。
        """
        tokens = self.tokenize(text, **kwargs)
        token_ids: list[int] = []
        for token in tokens:
            token_id = self.tokenizer.token_to_id(token)
            if token_id is None:
                raise ValueError(f"voxcpm2 tokenizer cannot resolve token: {token!r}")
            token_ids.append(int(token_id))
        return token_ids

    def encode(self, text: str, **kwargs: object) -> list[int]:
        """兼容通用文本分段器的 ``encode`` 接口，返回 token ID 列表。

        Args:
            text: 待度量或切分的文本。
            **kwargs: 透传给 ``__call__`` 的可选参数。

        Returns:
            token ID 列表。
        """
        return self(text, **kwargs)


def load_voxcpm2_tokenizer(tokenizer_dir: str | Path) -> CharTokenizerWrapper:
    """从本地目录加载 VoxCPM2 ``tokenizer.json`` 并应用中文拆字包装。

    Args:
        tokenizer_dir: 包含 ``tokenizer.json`` 的目录路径。

    Returns:
        初始化完成的 ``CharTokenizerWrapper`` 实例。
    """
    tokenizer_file = Path(tokenizer_dir) / "tokenizer.json"
    return CharTokenizerWrapper(Tokenizer.from_file(str(tokenizer_file)))


__all__ = [
    "CharTokenizerWrapper",
    "load_voxcpm2_tokenizer",
]
