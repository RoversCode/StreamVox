"""只保留当前音色的不可变 KV。替换音色或取消请求不保留目标文本。"""

from __future__ import annotations


class PrefixState:
    """实现统一阶段用到的前缀协议，快照只读，增量写入使用新的 MLX 数组。"""

    max_sequences = 1

    @property
    def prefix_cache(self):
        return self

    @staticmethod
    def make_prefix_cache_key(prompt_fp):
        return prompt_fp

    def invalidate_all(self):
        self._prefix_key = self._prefix = None
        self._prefix_len = 0
        self._restore_prefix(())

    def prepare_for_request(self, cache_key, *, target_seq_ids, prefill_fn):
        seq_ids = tuple(target_seq_ids)
        if not seq_ids or seq_ids != tuple(range(len(seq_ids))) or len(seq_ids) > self.max_sequences:
            raise ValueError("无效的前缀目标序列")
        hit = self._prefix_key is not None and self._prefix_key == cache_key
        if not hit:
            self.invalidate_all()
            try:
                length = prefill_fn(0)
                actual, cache = self._snapshot_prefix()
                if length != actual or (length and cache is None):
                    raise RuntimeError("参考前缀未完整生成")
            except BaseException:
                self.invalidate_all()
                raise
            self._prefix = cache
            self._prefix_len = length
            self._prefix_key = cache_key
        self._restore_prefix(seq_ids)
        return self._prefix_len, hit

    def finish_request(self, *, succeeded, target_seq_ids):
        # 只保留独立快照。即使取消或出错，下一次也从最后一次完整的参考前缀开始。
        self._restore_prefix(())
