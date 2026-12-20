"""MOSS 全局 Transformer 的预填充和逐帧解码共用同一套 ONNX Runtime 权重。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .onnx_graph import model_type

_PREFILL = "d56126dcd0574c2f15d98fc6b35eda68d0386b5bd9c5e38e28548d6f2ea8f3db"
_STEP = "698cbc2fc1c2feca16e5895614ed52bbb32ded10f236c076f477b2e69abf32d8"


def _shared_graph(prefill: Path, step: Path) -> bytes:
    """将原解码图的位置和可见性改成显式输入，保留全部网络计算和 24 个 KV 输出。"""
    data = step.read_bytes()
    if (
        prefill.parent != step.parent
        or hashlib.sha256(prefill.read_bytes()).hexdigest() != _PREFILL
        or hashlib.sha256(data).hexdigest() != _STEP
    ):
        raise ValueError("MOSS 计算图版本不匹配")
    model = model_type().FromString(data)
    graph = model.graph
    for name, dtype, shape in (
        ("position_ids", 7, ("batch", "step_seq")),  # INT64
        ("causal", 9, ("batch", 1, "step_seq", "total_seq")),  # BOOL
    ):
        tensor = graph.input.add(name=name).type.tensor
        tensor.elem_type = dtype
        for size in shape:
            if isinstance(size, int):
                tensor.shape.dim.add(value=size)
            else:
                tensor.shape.dim.add(symbol=size)

    positions = masks = 0
    for node in graph.node:
        if (
            node.op_type == "Cast"
            and node.output[0].startswith("/rotary_emb")
            and node.output[0].endswith("/Cast_output_0")
        ):
            node.input[0] = "position_ids"
            positions += 1
        if node.op_type == "Not" and node.input[0].startswith("/And"):
            node.input[0] = "causal"
            masks += 1
    if positions != 12 or masks != 12:
        raise ValueError("MOSS 层数与计算图不符")

    # 原图已拓扑排序，反向删除不再参与输出的单步位置和掩码节点。
    active = {item.name for item in graph.output}
    for i in reversed(range(len(graph.node))):
        node = graph.node[i]
        if active.intersection(node.output):
            active.update(node.input)
        else:
            del graph.node[i]
    for i in reversed(range(len(graph.input))):
        if graph.input[i].name not in active:
            del graph.input[i]
    return model.SerializeToString()


class MossGlobalSession:
    """为上游的两个调用入口保留各自的输入格式，共享原始 FP32 矩阵及其预打包副本。"""

    def __init__(self, prefill: Path, step: Path, *, manifest: dict | None = None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.add_session_config_entry(
            "session.model_external_initializers_file_folder_path", str(step.parent.resolve())
        )
        self.last_hit = False
        self.providers = ("CPUExecutionProvider",)
        self._manifest = manifest
        self._prefix = None
        self.session = ort.InferenceSession(
            _shared_graph(prefill, step), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.session.disable_fallback()
        self._empty_past = {
            item.name: np.empty((1, 0, 12, 64), dtype=np.float32)
            for item in self.session.get_inputs()
            if item.name.startswith("past_")
        }
        self._output_names = tuple(output.name for output in self.session.get_outputs())
        self._keys = [name.replace("present_", "past_") for name in self._output_names[1:]]

    def _prefix_length(self, ids):
        """只缓存克隆模式中固定的参考音色和角色模板，不缓存待合成的文本。"""
        if self._manifest is None:
            return 0
        config = self._manifest["tts_config"]
        templates = self._manifest["prompt_templates"]
        start = len(templates["user_prompt_prefix_token_ids"])
        tokens = ids[0, :, 0]
        if len(tokens) <= start or tokens[start] != config["audio_start_token_id"]:
            return 0
        ends = np.flatnonzero(tokens[start + 1 :] == config["audio_end_token_id"])
        if not len(ends):
            return 0
        end = start + 1 + int(ends[0])
        fixed = templates["user_prompt_after_reference_token_ids"]
        if not np.array_equal(tokens[end + 1 : end + 1 + len(fixed)], fixed):
            return 0
        # 限定一份缓存且按 16 行对齐。为新文本保留足够的连续行，
        # 避免最后一行改用数值舍入不同的单向量内核。
        suffix = len(templates["assistant_prompt_prefix_token_ids"]) + 1
        stop = min(end + 1 + len(fixed) + suffix - 16, 512)
        return max(0, stop // 16 * 16)

    def _prefill_rows(self, ids):
        length = ids.shape[1]
        stop = self._prefix_length(ids)
        previous = self._prefix
        hit = stop and previous is not None and np.array_equal(previous[0], ids[:, :stop])
        self.last_hit = bool(hit)
        offset = stop if hit else 0
        past = previous[2] if hit else self._empty_past
        result = self.session.run(
            None,
            {
                "input_ids": ids[:, offset:],
                "position_ids": np.arange(offset, length, dtype=np.int64)[None],
                "causal": np.tri(length - offset, length, offset, dtype=bool)[None, None],
                **past,
            },
        )
        if hit:
            result[0] = np.concatenate((previous[1], result[0]), axis=1)
        elif stop:
            self._prefix = (
                ids[:, :stop].copy(),
                result[0][:, :stop].copy(),
                {name: array[:, :stop].copy() for name, array in zip(self._keys, result[1:], strict=True)},
            )
        return result

    def run(self, inputs, *, keep_outputs_on_device=False, run_options=None):
        if keep_outputs_on_device or run_options is not None:
            raise ValueError("共享 MOSS 全局图仅接受 CPU 上的原始模型")
        if "attention_mask" in inputs:
            ids = inputs["input_ids"]
            if ids.shape[0] != 1 or not inputs["attention_mask"].all():
                raise ValueError("共享 MOSS 前缀需要单条未填充的输入")
            results = self._prefill_rows(ids)
        else:
            feed = inputs.copy()
            positions = feed.pop("past_valid_lengths").astype(np.int64)[:, None]
            total = feed["past_key_0"].shape[1] + 1
            causal = np.arange(total)[None, None, None, :] <= positions[:, None, :, None]
            results = self.session.run(None, {**feed, "position_ids": positions, "causal": causal})
        return dict(zip(self._output_names, results, strict=True))

    def close(self):
        self._prefix = self.session = None
