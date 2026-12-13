"""验证统一 Layer 2 PrefixKVCache 的单分支复用、CFG seq_cp 扇出、LoRA 隔离与异常失效边界。"""

from __future__ import annotations

import numpy as np
import pytest

from streamvox.stages.prefix_cache import PrefixCacheKey, PrefixKVCache


class FakeLlamaContext:
    """记录原生 KV 操作（clear_memory / seq_rm / seq_cp / state_seq）的轻量替身。"""

    def __init__(self) -> None:
        self.events: list[tuple[object, ...]] = []
        self.sequences: dict[int, list[int]] = {}
        self.fail_seq_rm = False
        self.fail_seq_cp = False

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        self.events.append(("clear_memory", clear_data))
        self.sequences.clear()

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> None:
        self.events.append(("seq_rm", seq_id, p0, p1))
        if self.fail_seq_rm:
            self.fail_seq_rm = False
            raise RuntimeError("模拟 seq_rm 失败")
        if p0 < 0 or p0 == 0:
            self.sequences.pop(seq_id, None)
            return
        seq = self.sequences.get(seq_id, [])
        self.sequences[seq_id] = seq[:p0] if p1 < 0 else seq[:p0] + seq[p1:]

    def seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        self.events.append(("seq_cp", src_seq_id, dst_seq_id, p0, p1))
        if self.fail_seq_cp:
            self.fail_seq_cp = False
            raise RuntimeError("模拟 seq_cp 失败")
        src = self.sequences.get(src_seq_id, [])
        self.sequences[dst_seq_id] = list(src[: None if p1 < 0 else p1])

    def seq_keep(self, seq_id: int) -> None:
        self.events.append(("seq_keep", seq_id))
        kept = self.sequences.get(seq_id)
        self.sequences = {} if kept is None else {seq_id: kept}

    def export_seq_state(self, seq_id: int) -> bytearray:
        self.events.append(("export", seq_id))
        return bytearray(f"state:{seq_id}:{len(self.sequences.get(seq_id, []))}".encode("utf-8"))

    def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
        self.events.append(("import", seq_id, len(data)))
        text = bytes(data).decode("utf-8")
        length = int(text.rsplit(":", 1)[1])
        self.sequences[seq_id] = list(range(length))
        return len(data)


def _key(prompt_fp: str, *, adapter_fp: str = "base", n_ctx: int = 1024) -> PrefixCacheKey:
    return PrefixCacheKey(
        model_id="breeze-tts-2-gguf",
        stage_id="backbone",
        adapter_fingerprint=adapter_fp,
        prompt_fingerprint=prompt_fp,
        n_ctx=n_ctx,
        kv_dtype=0,
    )


def test_single_branch_reuses_vram_prefix_and_cfg_fans_out_via_seq_cp() -> None:
    """同参考单分支热命中走 seq_rm 截断后缀，CFG 双分支通过 seq_cp 从 seq 0 扇出零重算。"""
    ctx = FakeLlamaContext()
    cache = PrefixKVCache(ctx, stage_id="backbone", model_id="breeze-tts-2-gguf")
    prefill_calls = 0

    def prefill(seq_id: int) -> int:
        nonlocal prefill_calls
        prefill_calls += 1
        ctx.sequences[seq_id] = list(range(4))
        return 4

    key = _key("ref-a")
    length, hit = cache.prepare_for_request(key, target_seq_ids=(0,), prefill_fn=prefill)
    assert (length, hit) == (4, False) and prefill_calls == 1
    ctx.sequences[0].extend([10, 11])
    cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 第二次单分支命中热显存，不触发 prefill，且后缀被截断回长度 4。
    length, hit = cache.prepare_for_request(key, target_seq_ids=(0,), prefill_fn=prefill)
    assert (length, hit) == (4, True) and prefill_calls == 1
    assert len(ctx.sequences[0]) == 4
    cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 第三次 CFG 双分支命中同一参考：经由 seq_cp(0 -> 1) 共享前缀，零重算！
    length, hit = cache.prepare_for_request(key, target_seq_ids=(0, 1), prefill_fn=prefill)
    assert (length, hit) == (4, True) and prefill_calls == 1
    assert ("seq_cp", 0, 1, 0, 4) in ctx.events
    assert len(ctx.sequences[0]) == 4 and len(ctx.sequences[1]) == 4
    cache.finish_request(succeeded=True, target_seq_ids=(0, 1))


def test_changed_prompt_or_lora_fingerprint_isolates_prefix_cache() -> None:
    """参考内容或 LoRA 适配器指纹任一变化，都强制隔离并禁止复用旧 KV。"""
    ctx = FakeLlamaContext()
    cache = PrefixKVCache(ctx, stage_id="backbone", model_id="breeze-tts-2-gguf", max_host_bytes=0)
    prefill_calls = 0

    def prefill(seq_id: int) -> int:
        nonlocal prefill_calls
        prefill_calls += 1
        ctx.sequences[seq_id] = list(range(6))
        return 6

    k_base = _key("ref-a", adapter_fp="base")
    k_lora = _key("ref-a", adapter_fp="lora-alice-1.0")
    k_ref_b = _key("ref-b", adapter_fp="base")

    assert cache.prepare_for_request(k_base, target_seq_ids=(0,), prefill_fn=prefill) == (6, False)
    cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 切换 LoRA 指纹必须未命中并重新 prefill，杜绝跨音色 KV 污染。
    assert cache.prepare_for_request(k_lora, target_seq_ids=(0,), prefill_fn=prefill) == (6, False)
    cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 切换参考文本指纹必须未命中并重新 prefill。
    assert cache.prepare_for_request(k_ref_b, target_seq_ids=(0,), prefill_fn=prefill) == (6, False)
    cache.finish_request(succeeded=True, target_seq_ids=(0,))
    assert prefill_calls == 3


def test_rebind_context_and_failed_request_invalidate_vram_state() -> None:
    """上下文扩容重绑或失败/取消收尾必须失效显存前缀，并拒绝未收尾时重入。"""
    ctx = FakeLlamaContext()
    cache = PrefixKVCache(ctx, stage_id="backbone", model_id="breeze-tts-2-gguf", max_host_bytes=0)
    prefill_calls = 0

    def prefill(seq_id: int) -> int:
        nonlocal prefill_calls
        prefill_calls += 1
        ctx.sequences[seq_id] = list(range(5))
        return 5

    key = _key("ref-x")
    cache.prepare_for_request(key, target_seq_ids=(0,), prefill_fn=prefill)

    with pytest.raises(RuntimeError, match="尚未完成"):
        cache.prepare_for_request(key, target_seq_ids=(0,), prefill_fn=prefill)

    # 取消/失败收尾后显存缓存被清空，下次必须重新计算。
    cache.finish_request(succeeded=False, target_seq_ids=(0,))
    assert cache.active_key is None
    assert cache.prepare_for_request(key, target_seq_ids=(0,), prefill_fn=prefill) == (5, False)
    cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 上下文扩容重绑后旧显存失效。
    new_ctx = FakeLlamaContext()
    cache.rebind_context(new_ctx)
    assert cache.active_key is None
    assert cache.prepare_for_request(key, target_seq_ids=(0,), prefill_fn=prefill) == (5, False)
    cache.finish_request(succeeded=True, target_seq_ids=(0,))
    assert prefill_calls == 3
