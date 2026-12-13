"""验证 Breeze 请求级目标文本批编码、说话人槽位规范化及有界参考前缀缓存。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from streamvox.families.breeze import templates


class FakeTokenizer:
    """用固定编号观察官方分词往返及各文本段的处理顺序。"""

    def __init__(self):
        self.calls = []
        self.tokens = {
            "[S0]参考。": [2, 11, 12, 1],
            "[S0]另一参考。": [2, 41, 42, 1],
            "[S1]参考。": [2, 51, 52, 1],
            "[S0]<ins_bos>自然。<ins_eos>目标。": [2, 21, 22, 23, 24, 1],
            "[S0]目标。": [2, 31, 1],
        }
        self.source_ids = {text: [100 + index] for index, text in enumerate(self.tokens)}

    def encode(self, text, *, add_special_tokens):
        self.calls.append(("encode", text, add_special_tokens))
        if add_special_tokens:
            return SimpleNamespace(ids=self.source_ids[text])
        rendered = {f"<bos>{segment}<eos>": ids for segment, ids in self.tokens.items()}
        return SimpleNamespace(ids=rendered[text])

    def decode(self, ids, *, skip_special_tokens):
        self.calls.append(("decode", tuple(ids), skip_special_tokens))
        assert skip_special_tokens is False
        source = next(text for text, source_ids in self.source_ids.items() if source_ids == ids)
        return f"<bos>{source}<eos>"


class FakeTextEncoder:
    """记录文本编码输入，以词编号、位置和调用轮次区分输出来源。"""

    def __init__(self):
        self.calls = []

    def run(self, feeds):
        self.calls.append({name: value.copy() for name, value in feeds.items()})
        ids, mask = feeds["input_ids"], feeds["attention_mask"]
        result = np.empty((*ids.shape, 4), dtype=np.float32)
        result[:, :, 0] = ids
        result[:, :, 1] = np.arange(ids.shape[1])
        result[:, :, 2] = mask.sum(axis=1, keepdims=True)
        result[:, :, 3] = len(self.calls)
        return {"embeddings": result}


class FakeAudioEmbedder:
    """记录音频码本查表输入并返回固定隐藏向量。"""

    def __init__(self):
        self.calls = []

    def __call__(self, codes: np.ndarray) -> np.ndarray:
        self.calls.append(codes.copy())
        return np.full((codes.shape[0], 4), 7.0, dtype=np.float32)


@pytest.fixture
def components():
    return FakeTokenizer(), FakeTextEncoder(), FakeAudioEmbedder()


@pytest.fixture
def audio_codes():
    return np.full((2, 16), 9, dtype=np.int64)


def test_reference_prefix_can_be_prepared_and_cached_without_target_text(components, audio_codes):
    """准备阶段可以独立得到完整参考前缀，相同参考二次命中零重算。"""
    tokenizer, encoder, audio_embed = components
    cache = templates.ReferencePrefixCache()

    first = templates.build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=encoder,
        audio_embed_fn=audio_embed,
        prompt_text="参考。",
        audio_codes=audio_codes,
        hidden_size=4,
        eos_code=0,
        num_codebooks=16,
        prefix_cache=cache,
    )
    second = templates.build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=encoder,
        audio_embed_fn=audio_embed,
        prompt_text="参考。",
        audio_codes=audio_codes,
        hidden_size=4,
        eos_code=0,
        num_codebooks=16,
        prefix_cache=cache,
    )

    assert first is not None and second is first
    assert first.embeddings.shape == (7, 4) and first.embeddings.dtype == np.float32
    assert first.length == 7
    assert len(encoder.calls) == len(audio_embed.calls) == 1
    np.testing.assert_array_equal(encoder.calls[0]["input_ids"], [[2, 11, 12, 1]])
    np.testing.assert_array_equal(audio_embed.calls[0][:2], audio_codes)
    np.testing.assert_array_equal(audio_embed.calls[0][-1], np.zeros(16, dtype=np.int64))
    np.testing.assert_array_equal(first.embeddings[:4, 0], [2, 11, 12, 1])
    np.testing.assert_array_equal(first.embeddings[4:], np.full((3, 4), 7.0))


def test_empty_reference_prefix_avoids_encoding(components):
    """无参考音频且无软前缀时返回 None 且不触碰编码器。"""
    tokenizer, encoder, audio_embed = components
    prefix = templates.build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=encoder,
        audio_embed_fn=audio_embed,
        prompt_text=None,
        audio_codes=np.empty((0, 16), dtype=np.int64),
        hidden_size=4,
        eos_code=0,
        num_codebooks=16,
    )
    assert prefix is None
    assert not tokenizer.calls and not encoder.calls and not audio_embed.calls


def test_speaker_slot_switches_cache_key_and_rejects_invalid_slot(components, audio_codes):
    """说话人槽位变化必须改变缓存键与前缀指纹，非法槽位应被拒绝。"""
    tokenizer, encoder, audio_embed = components
    cache = templates.ReferencePrefixCache()
    s0 = templates.build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=encoder,
        audio_embed_fn=audio_embed,
        prompt_text="参考。",
        audio_codes=audio_codes,
        hidden_size=4,
        eos_code=0,
        num_codebooks=16,
        speaker_slot="[S0]",
        prefix_cache=cache,
    )
    s1 = templates.build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=encoder,
        audio_embed_fn=audio_embed,
        prompt_text="参考。",
        audio_codes=audio_codes,
        hidden_size=4,
        eos_code=0,
        num_codebooks=16,
        speaker_slot="[S1]",
        prefix_cache=cache,
    )
    assert s0 is not None and s1 is not None
    assert s0.prompt_fingerprint != s1.prompt_fingerprint
    assert len(encoder.calls) == 2

    with pytest.raises(ValueError, match="说话人槽位"):
        templates.normalize_speaker_slot("[S99]")


def test_cfg_targets_use_independent_padded_rows_and_trim_outputs(components):
    """正负目标文本打包单次编码，各自按真实长度截断，不混入右侧零填充。"""
    tokenizer, encoder, _audio_embed = components
    branches = templates.build_target_embeddings(
        tokenizer=tokenizer,
        text_encoder=encoder,
        text="目标。",
        instructions=["自然。", ""],
        hidden_size=4,
    )

    assert len(encoder.calls) == 1
    np.testing.assert_array_equal(
        encoder.calls[0]["input_ids"],
        [[2, 21, 22, 23, 24, 1], [2, 31, 1, 0, 0, 0]],
    )
    np.testing.assert_array_equal(
        encoder.calls[0]["attention_mask"],
        [[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]],
    )
    assert [value.shape for value in branches] == [(6, 4), (3, 4)]
    assert all(value.dtype == np.float32 for value in branches)
    np.testing.assert_array_equal(branches[0][:, 0], [2, 21, 22, 23, 24, 1])
    np.testing.assert_array_equal(branches[1][:, 0], [2, 31, 1])
    np.testing.assert_array_equal(branches[1][:, 2], [3, 3, 3])
    assert tokenizer.calls == [
        ("encode", "[S0]<ins_bos>自然。<ins_eos>目标。", True),
        ("decode", (103,), False),
        ("encode", "<bos>[S0]<ins_bos>自然。<ins_eos>目标。<eos>", False),
        ("encode", "[S0]目标。", True),
        ("decode", (104,), False),
        ("encode", "<bos>[S0]目标。<eos>", False),
    ]


def test_reference_cache_honors_size_limit_and_evicts_lru(components, audio_codes):
    """缓存超出字节预算时拒绝驻留或按 LRU 淘汰最久未用条目。"""
    assert templates.REFERENCE_PREFIX_CACHE_LIMIT_BYTES == 32 * 1024 * 1024
    tokenizer, encoder, audio_embed = components

    small_cache = templates.ReferencePrefixCache(max_bytes=111)
    for _ in range(2):
        templates.build_reference_prefix(
            tokenizer=tokenizer,
            text_encoder=encoder,
            audio_embed_fn=audio_embed,
            prompt_text="参考。",
            audio_codes=audio_codes,
            hidden_size=4,
            eos_code=0,
            num_codebooks=16,
            prefix_cache=small_cache,
        )
    assert len(encoder.calls) == 2

    one_slot_cache = templates.ReferencePrefixCache(max_bytes=112)
    templates.build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=encoder,
        audio_embed_fn=audio_embed,
        prompt_text="参考。",
        audio_codes=audio_codes,
        hidden_size=4,
        eos_code=0,
        num_codebooks=16,
        prefix_cache=one_slot_cache,
    )
    templates.build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=encoder,
        audio_embed_fn=audio_embed,
        prompt_text="另一参考。",
        audio_codes=audio_codes,
        hidden_size=4,
        eos_code=0,
        num_codebooks=16,
        prefix_cache=one_slot_cache,
    )
    templates.build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=encoder,
        audio_embed_fn=audio_embed,
        prompt_text="参考。",
        audio_codes=audio_codes,
        hidden_size=4,
        eos_code=0,
        num_codebooks=16,
        prefix_cache=one_slot_cache,
    )
    assert len(encoder.calls) == 5


@pytest.mark.parametrize("instruction, expected_ids", [("", [2, 31, 1]), ("自然。", [2, 21, 22, 23, 24, 1])])
def test_single_branch_keeps_unpadded_graph_inputs(components, instruction, expected_ids):
    """单分支继续使用原始长度和全有效掩码，不引入额外填充。"""
    tokenizer, encoder, _audio_embed = components
    branches = templates.build_target_embeddings(
        tokenizer=tokenizer,
        text_encoder=encoder,
        text="目标。",
        instructions=[instruction],
        hidden_size=4,
    )
    assert len(branches) == len(encoder.calls) == 1
    np.testing.assert_array_equal(encoder.calls[0]["input_ids"], [expected_ids])
    np.testing.assert_array_equal(encoder.calls[0]["attention_mask"], np.ones((1, len(expected_ids))))


def test_hidden_size_mismatch_and_empty_instructions_are_rejected(components, audio_codes):
    """图输出维度不符与空分支列表必须被明确拒绝。"""
    tokenizer, encoder, audio_embed = components
    with pytest.raises(ValueError, match="维度与主干不匹配"):
        templates.build_reference_prefix(
            tokenizer=tokenizer,
            text_encoder=encoder,
            audio_embed_fn=audio_embed,
            prompt_text="参考。",
            audio_codes=audio_codes,
            hidden_size=5,
            eos_code=0,
            num_codebooks=16,
        )

    tokenizer.calls.clear()
    encoder.calls.clear()
    with pytest.raises(ValueError, match="至少一个"):
        templates.build_target_embeddings(
            tokenizer=tokenizer,
            text_encoder=encoder,
            text="目标。",
            instructions=[],
            hidden_size=4,
        )
    assert not tokenizer.calls and not encoder.calls
