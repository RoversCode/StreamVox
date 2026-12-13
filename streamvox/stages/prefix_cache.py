"""管理双层 KV Prefix 缓存，并以适配器指纹强制隔离防止跨音色污染。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:
    from ..backends.llama.runtime import LlamaContext


@dataclass(frozen=True, slots=True)
class PrefixCacheKey:
    """KV 前缀缓存的强约束复合键。

    业务意图：
    LoRA 会直接改变注意力层 Q/K/V 线性投影；将 ``adapter_fingerprint`` 强制纳入主键，
    可在数据结构层面彻底阻断跨 LoRA 或跨 ``scale`` 复用历史 KV 的音色污染风险。

    Args:
        model_id: 当前底座模型标识。
        stage_id: 所属推理阶段标识（如 ``backbone``、``slow``、``base_lm``）。
        adapter_fingerprint: 当前生效 LoRA 组合的确定性指纹（无 LoRA 时为 ``"base"``）。
        prompt_fingerprint: 参考提示内容的稳定哈希摘要。
        n_ctx: 当前上下文容量配置，防止跨上下文尺寸复用不兼容的序列化状态。
        kv_dtype: KV 缓存原生数据类型枚举值（如 F16/F32）。
    """

    model_id: str
    stage_id: str
    adapter_fingerprint: str
    prompt_fingerprint: str
    n_ctx: int
    kv_dtype: int

    def __post_init__(self) -> None:
        """校验主键必填字段，防止空指纹绕过缓存隔离。"""
        if not self.model_id or not self.stage_id:
            raise ValueError("model_id 与 stage_id 均不能为空。")
        if not self.adapter_fingerprint:
            raise ValueError("adapter_fingerprint 不能为空，纯底座请传 'base'。")
        if not self.prompt_fingerprint:
            raise ValueError("prompt_fingerprint 不能为空。")
        if self.n_ctx <= 0:
            raise ValueError("n_ctx 必须为正整数。")


@dataclass(slots=True)
class PrefixSlotEntry:
    """记录单个前缀在显存或主机温态中的驻留信息。"""

    key: PrefixCacheKey
    prefix_length: int
    vram_seq_id: int | None = None
    host_snapshot: bytearray | None = None


class PrefixKVCache:
    """统一管理 VRAM 原地复用（seq_rm / seq_cp）与主机温态快照（state_seq）。

    Args:
        context: 受管理的原生 ``LlamaContext`` 实例。
        stage_id: 逻辑阶段标识。
        model_id: 模型标识。
        max_host_bytes: 主机温态快照 LRU 缓存上限字节数；为 0 时禁用主机快照。
        vram_slot_seq_ids: 可选的专用显存前缀槽位序列编号列表（与推理工作序列编号互斥）。
    """

    def __init__(
        self,
        context: LlamaContext,
        *,
        stage_id: str,
        model_id: str,
        max_host_bytes: int = 512 * 1024 * 1024,
        vram_slot_seq_ids: Sequence[int] = (),
    ) -> None:
        if max_host_bytes < 0:
            raise ValueError("max_host_bytes 不能为负数。")
        self._context = context
        self.stage_id = stage_id
        self.model_id = model_id
        self.max_host_bytes = int(max_host_bytes)
        self._vram_slot_pool: tuple[int, ...] = tuple(int(seq_id) for seq_id in vram_slot_seq_ids)
        self._vram_slots: OrderedDict[PrefixCacheKey, PrefixSlotEntry] = OrderedDict()
        self._host_lru: OrderedDict[PrefixCacheKey, PrefixSlotEntry] = OrderedDict()
        self._host_bytes: int = 0
        self._active_entry: PrefixSlotEntry | None = None
        self._in_request: bool = False

    @property
    def active_key(self) -> PrefixCacheKey | None:
        """返回当前热驻留在主工作序列上的前缀键。"""
        return None if self._active_entry is None else self._active_entry.key

    @property
    def host_cached_bytes(self) -> int:
        """返回主机温态 LRU 缓存当前占用的总字节数。"""
        return self._host_bytes

    def rebind_context(self, context: LlamaContext) -> None:
        """在上下文扩容重建后重新绑定上下文并清空已失效的显存槽位。

        Args:
            context: 重建后的新 ``LlamaContext`` 实例。
        """
        if self._in_request:
            raise RuntimeError("请求执行期间禁止重新绑定 PrefixKVCache 上下文。")
        self._context = context
        self.invalidate_vram()

    def prepare_for_request(
        self,
        key: PrefixCacheKey,
        *,
        target_seq_ids: Sequence[int],
        prefill_fn: Callable[[int], int],
    ) -> tuple[int, bool]:
        """为本次推理请求准备前缀 KV 状态，按热显存 -> 多槽显存 -> 主机快照 -> 现算顺序查找。

        Args:
            key: 包含 ``adapter_fingerprint`` 的前缀缓存主键。
            target_seq_ids: 本次请求要使用的工作序列编号列表（单分支为 ``[0]``，CFG 为 ``[0, 1]``）。
            prefill_fn: 缓存未命中时触发的回调，接收主序列编号并返回实际写入的前缀长度。

        Returns:
            ``(prefix_length, cache_hit)`` 二元组。

        Raises:
            RuntimeError: 上一请求尚未调用 ``finish_request`` 收尾时抛出。
            ValueError: ``target_seq_ids`` 为空、重复、与专用槽位冲突，或回调返回负长度时抛出。
        """
        if self._in_request:
            raise RuntimeError("上一请求尚未完成 KV 前缀收尾，请先调用 finish_request。")
        seq_ids = tuple(int(seq_id) for seq_id in target_seq_ids)
        if not seq_ids or len(set(seq_ids)) != len(seq_ids):
            raise ValueError("target_seq_ids 必须为非空且互不相同的序列编号。")
        if any(seq_id in self._vram_slot_pool for seq_id in seq_ids):
            raise ValueError("target_seq_ids 不能与专用 vram_slot_seq_ids 重叠。")

        primary_seq = seq_ids[0]
        aux_seqs = seq_ids[1:]

        # 1. 显存主工作序列热命中：零重算、零 PCIe，仅截断可能残留的后缀并扇出给 CFG 辅助分支。
        if (
            self._active_entry is not None
            and self._active_entry.key == key
            and self._active_entry.vram_seq_id == primary_seq
        ):
            prefix_len = self._active_entry.prefix_length
            self._context.seq_rm(primary_seq, prefix_len, -1)
            self._fan_out_prefix(primary_seq, aux_seqs, prefix_len)
            self._in_request = True
            return prefix_len, True

        # 2. 专用显存多槽热命中：从常驻前缀槽直接显存内复制到工作序列。
        slot_entry = self._vram_slots.get(key)
        if slot_entry is not None and slot_entry.vram_seq_id is not None:
            self._vram_slots.move_to_end(key)
            prefix_len = slot_entry.prefix_length
            self._clear_work_sequences(seq_ids)
            for dst_seq in seq_ids:
                self._context.seq_cp(slot_entry.vram_seq_id, dst_seq, 0, prefix_len)
            self._active_entry = PrefixSlotEntry(key=key, prefix_length=prefix_len, vram_seq_id=primary_seq)
            self._in_request = True
            return prefix_len, True

        # 切出旧工作前缀前，若允许主机温态缓存则优先备份，避免切换 LoRA/角色后丢失热身状态。
        self._stash_active_to_host_if_needed()

        # 3. 主机温态快照命中：通过 seq 级状态 API 恢复，避免全上下文拷贝。
        host_entry = self._host_lru.get(key)
        if host_entry is not None and host_entry.host_snapshot is not None:
            self._clear_work_sequences(seq_ids)
            restored = self._context.import_seq_state(primary_seq, host_entry.host_snapshot)
            if restored > 0:
                self._host_lru.move_to_end(key)
                prefix_len = host_entry.prefix_length
                self._fan_out_prefix(primary_seq, aux_seqs, prefix_len)
                self._active_entry = PrefixSlotEntry(key=key, prefix_length=prefix_len, vram_seq_id=primary_seq)
                self._promote_to_vram_slot(key, primary_seq, prefix_len)
                self._in_request = True
                return prefix_len, True
            # 快照已损坏或与底层状态不兼容：立刻驱逐并归还主机缓存预算，防止后续同键重复踩坑。
            self._evict_host_entry(key)

        # 4. 全部未命中（包括 LoRA 切换或 scale 变动导致指纹不匹配）：清理工作序列并执行回调现算。
        self._active_entry = None
        self._clear_work_sequences(seq_ids)
        try:
            prefix_len = int(prefill_fn(primary_seq))
        except BaseException:
            self._clear_work_sequences(seq_ids)
            raise
        if prefix_len < 0:
            self._clear_work_sequences(seq_ids)
            raise ValueError("prefill_fn 返回的 prefix_length 不能为负数。")

        if prefix_len > 0:
            self._fan_out_prefix(primary_seq, aux_seqs, prefix_len)
            self._active_entry = PrefixSlotEntry(key=key, prefix_length=prefix_len, vram_seq_id=primary_seq)
            self._promote_to_vram_slot(key, primary_seq, prefix_len)
        self._in_request = True
        return prefix_len, False

    def finish_request(self, *, succeeded: bool, target_seq_ids: Sequence[int]) -> None:
        """请求结束后截断目标后缀以保留可复用前缀，异常或取消时清空工作序列。

        Args:
            succeeded: 本次请求是否完整且正常结束。
            target_seq_ids: 本次请求使用的工作序列编号列表。
        """
        if not self._in_request:
            return
        self._in_request = False
        seq_ids = tuple(int(seq_id) for seq_id in target_seq_ids)
        if not seq_ids:
            return
        primary_seq = seq_ids[0]
        aux_seqs = seq_ids[1:]

        if not succeeded or self._active_entry is None or self._active_entry.prefix_length <= 0:
            self._active_entry = None
            self._clear_work_sequences(seq_ids)
            return

        try:
            # 仅删除本次请求追加的目标后缀与 CFG 辅助分支，主分支 [0, prefix_length) 原地常驻显存。
            self._context.seq_rm(primary_seq, self._active_entry.prefix_length, -1)
            for aux_seq in aux_seqs:
                self._context.seq_rm(aux_seq, -1, -1)
        except BaseException:
            self._active_entry = None
            self._clear_work_sequences(seq_ids)
            raise

    def save_to_host(self, key: PrefixCacheKey, seq_id: int, prefix_length: int) -> bytearray:
        """显式导出指定序列的状态快照并写入主机温态 LRU 缓存。

        Args:
            key: 前缀缓存主键。
            seq_id: 待导出的序列编号。
            prefix_length: 该序列有效前缀长度。

        Returns:
            导出得到的 ``bytearray`` 原始序列状态。
        """
        snapshot = self._context.export_seq_state(int(seq_id))
        self._store_host_snapshot(key, int(prefix_length), snapshot)
        return snapshot

    def put_host_snapshot(self, key: PrefixCacheKey, prefix_length: int, snapshot: bytes | bytearray) -> None:
        """将外部（如磁盘 VoiceBundle）已序列化的前缀状态装入主机温态缓存。

        Args:
            key: 前缀缓存主键。
            prefix_length: 前缀长度。
            snapshot: 序列状态字节缓冲。
        """
        self._store_host_snapshot(key, int(prefix_length), bytearray(snapshot))

    def invalidate_vram(self) -> None:
        """仅清空显存侧热态与多槽记录，保留主机温态快照。"""
        self._active_entry = None
        self._vram_slots.clear()
        self._in_request = False

    def invalidate_all(self) -> None:
        """彻底清空显存与主机侧全部前缀状态，并重置底层上下文 KV 内存。"""
        self._active_entry = None
        self._vram_slots.clear()
        self._host_lru.clear()
        self._host_bytes = 0
        self._in_request = False
        self._context.clear_memory()

    def _clear_work_sequences(self, seq_ids: Sequence[int]) -> None:
        """清理工作序列；当存在专用显存前缀槽位时逐序列清理以免误伤常驻槽位。"""
        if not self._vram_slots:
            self._context.clear_memory()
            return
        for seq_id in seq_ids:
            self._context.seq_rm(int(seq_id), -1, -1)

    def _fan_out_prefix(self, src_seq: int, aux_seqs: Sequence[int], prefix_len: int) -> None:
        """将主分支的前缀 KV 显存内零重算复制到其余 CFG 分支。"""
        if prefix_len <= 0 or not aux_seqs:
            return
        for dst_seq in aux_seqs:
            self._context.seq_rm(dst_seq, -1, -1)
            self._context.seq_cp(src_seq, dst_seq, 0, prefix_len)

    def _promote_to_vram_slot(self, key: PrefixCacheKey, src_seq: int, prefix_len: int) -> None:
        """在配置了专用显存多槽位时，将热点前缀复制到 LRU 显存槽位。"""
        if not self._vram_slot_pool or prefix_len <= 0 or key in self._vram_slots:
            return
        used_slots = {entry.vram_seq_id for entry in self._vram_slots.values() if entry.vram_seq_id is not None}
        free_slot = next((slot for slot in self._vram_slot_pool if slot not in used_slots), None)
        if free_slot is None:
            _evicted_key, evicted_entry = self._vram_slots.popitem(last=False)
            free_slot = evicted_entry.vram_seq_id
            if free_slot is None:
                return
            self._context.seq_rm(free_slot, -1, -1)
        self._context.seq_cp(src_seq, free_slot, 0, prefix_len)
        self._vram_slots[key] = PrefixSlotEntry(key=key, prefix_length=prefix_len, vram_seq_id=free_slot)

    def _stash_active_to_host_if_needed(self) -> None:
        """切换主工作序列前，将当前未落入主机 LRU 的前缀导出保存。"""
        entry = self._active_entry
        if entry is None or entry.prefix_length <= 0 or entry.vram_seq_id is None:
            return
        if self.max_host_bytes <= 0 or entry.key in self._host_lru:
            return
        snapshot = self._context.export_seq_state(entry.vram_seq_id)
        self._store_host_snapshot(entry.key, entry.prefix_length, snapshot)

    def _evict_host_entry(self, key: PrefixCacheKey) -> None:
        """从主机温态 LRU 缓存移除指定条目并扣减已占用字节数。"""
        removed = self._host_lru.pop(key, None)
        if removed is not None and removed.host_snapshot is not None:
            self._host_bytes -= len(removed.host_snapshot)

    def _store_host_snapshot(self, key: PrefixCacheKey, prefix_length: int, snapshot: bytearray) -> None:
        """按字节预算写入主机 LRU 缓存，超限时淘汰最久未用条目。"""
        size = len(snapshot)
        if self.max_host_bytes <= 0 or size == 0 or size > self.max_host_bytes:
            return
        self._evict_host_entry(key)
        while self._host_lru and self._host_bytes + size > self.max_host_bytes:
            _old_key, old_entry = self._host_lru.popitem(last=False)
            if old_entry.host_snapshot is not None:
                self._host_bytes -= len(old_entry.host_snapshot)
        self._host_lru[key] = PrefixSlotEntry(key=key, prefix_length=prefix_length, host_snapshot=snapshot)
        self._host_bytes += size
