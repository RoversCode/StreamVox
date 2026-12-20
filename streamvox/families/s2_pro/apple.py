"""同一套 S2-Pro 提示词、采样、流式调度和音色格式下的 Apple Silicon 执行阶段。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from ...backends.apple.prefix import PrefixState
from ...backends.apple.s2_codec import S2Codec
from ...backends.apple.s2_encoder import S2Encoder
from ...backends.apple.voice_transformer import S2_COUNT, S2_END_OF_TURN, S2_START, VoiceTransformer
from .prompt_builder import build_role_prefix_prompt
from .vocoder import DECODER_TAIL_CODES_KEY, S2ProCodecEncoder

_PAGE = 128


class AppleSlowStage(PrefixState):
    """仅计算合法的 4096 个声码和结束标记，保留跨段历史与一份不可变的参考前缀。"""

    def __init__(self, runtime, worker):
        self.worker = worker
        self.n_ctx = runtime.config.n_ctx
        if (
            runtime.tokenizer.semantic_begin_id != S2_START
            or runtime.tokenizer.semantic_end_id != S2_START + S2_COUNT - 1
            or runtime.im_end_id != S2_END_OF_TURN
            or runtime.num_codebooks != 10
            or runtime.codebook_size != S2_COUNT
        ):
            raise ValueError("S2 码本与 Metal 加速图不符")
        self.row_indices = np.append(np.arange(S2_START, S2_START + S2_COUNT), S2_END_OF_TURN)
        # 固定模拟码本，量化过程与用户的音色或参考录音无关。
        codes = np.random.default_rng(142).integers(0, S2_COUNT, (10, 64))
        probe = build_role_prefix_prompt(
            runtime.tokenizer, runtime.num_codebooks, ["你好，今天外面有点冷，记得带上外套。"], [codes]
        )
        calibration = runtime.assets.build_sequence_embeddings(
            probe.values, semantic_begin_id=S2_START, semantic_end_id=S2_START + S2_COUNT - 1
        )
        self._model = VoiceTransformer(runtime.paths["slow_gguf"], calibration=calibration[None])
        self._compiled = mx.compile(self._forward)
        self.invalidate_all()

    @property
    def context(self):
        return self

    def _snapshot_prefix(self):
        return self._position, self._cache

    def _restore_prefix(self, seq_ids):
        self._cache, self._position = (self._prefix, self._prefix_len) if seq_ids else (None, 0)

    def seq_rm(self, seq_id, start, end):
        if seq_id != 0 or start != self._prefix_len or end != -1:
            raise ValueError("只能将 S2 上下文复位到当前参考前缀")
        self._restore_prefix((0,))

    def _forward(self, x, offset, cache, valid):
        h, cache = self._model.forward(x, offset, cache, valid)
        return h, self._model.logits(h), cache

    def _decode(self, emb, start, *, single, extract_logits, extract_embeddings):
        n = len(emb)
        if start != self._position or n <= 0 or start + n > self.n_ctx:
            raise ValueError("S2 输入位置或上下文长度越界")
        if single:
            if self._cache is None or n != 1:
                raise ValueError("S2 逐帧解码需要已预填充的前缀")
            if start == self._cache[0].shape[2]:
                capacity = min((start // _PAGE + 1) * _PAGE, self.n_ctx)
                pads = [(0, 0), (0, 0), (0, capacity - start), (0, 0)]
                self._cache = [mx.pad(v, pads) for v in self._cache]
            offset = mx.array(start)
            valid = mx.arange(self._cache[0].shape[2]) <= offset
            x = mx.array(emb[None], dtype=mx.float16)
            h, logits, self._cache = self._compiled(x, offset, self._cache, valid)
        else:
            if self._cache is not None and self._cache[0].shape[2] != start:
                self._cache = [v[:, :, :start] for v in self._cache]
            # 按 256 个位置预填充，长参考音不分配完整的中间激活矩阵。
            for i in range(0, n, 256):
                x = mx.array(emb[None, i:i + 256], dtype=mx.float16)
                h, self._cache = self._model.forward(x, start + i, self._cache)
                if i + 256 < n:
                    mx.eval(self._cache)
            logits = self._model.logits(h) if extract_logits else None
        self._position += n
        mx.eval(h, self._cache, [] if logits is None else logits)
        return (np.asarray(logits) if extract_logits else None,
                np.asarray(h[:, -1]) if extract_embeddings else None)

    def prefill_embeddings(self, embeddings, *, start_positions, seq_ids, logit_slice=None, **kwargs):
        if len(embeddings) != 1 or tuple(seq_ids) != (0,) or logit_slice is not None:
            raise ValueError("S2 预填充只支持单序列和声码子集")
        return self.worker.call(self._decode, embeddings[0], start_positions[0], single=False, **kwargs)

    def step_embeddings(self, embeddings, *, positions, seq_ids, logit_slice=None, **kwargs):
        if tuple(seq_ids) != (0,) or logit_slice is not None:
            raise ValueError("S2 增量解码只支持单序列和声码子集")
        return self.worker.call(self._decode, embeddings, positions[0], single=True, **kwargs)

    def close(self):
        self.invalidate_all()
        self._compiled = None
        self.worker.call(self._model.close)


def _sample(scores, uniform, temperature, top_p, top_k):
    """按 StreamVox 的顺序先截断 top-k、top-p，再按温度抽样。"""
    scores = scores.reshape(-1)
    if temperature <= 0:
        return mx.argmax(scores).astype(mx.int32)
    indices = mx.argsort(-scores)
    if top_k > 0:
        indices = indices[:top_k]
    ordered = scores[indices]
    if top_p < 1:
        probs = mx.softmax(ordered, precise=True)
        keep = mx.concatenate([mx.array([True]), mx.cumsum(probs[:-1]) <= top_p])
        ordered = mx.where(keep, ordered, -mx.inf)
    cumulative = mx.cumsum(mx.softmax(ordered / max(temperature, 1e-5), precise=True))
    index = mx.minimum(mx.sum(cumulative <= uniform * cumulative[-1]), cumulative.size - 1)
    return indices[index].astype(mx.int32)


class AppleFastStage:
    def __init__(self, runtime, worker):
        self.worker = worker
        rng = np.random.default_rng(142)
        codes = rng.integers(0, S2_COUNT, (10, 64))
        hidden = rng.standard_normal((64, 1, runtime.assets.fast_embedding_dim)).astype("f") * 0.25
        probe = np.concatenate([hidden, runtime.assets.fast_embeddings[codes[:9].T]], axis=1)
        self._model = VoiceTransformer(Path(runtime.paths["fast_gguf"]), calibration=probe)
        self.n_embd = runtime.assets.fast_embedding_dim
        self._embedding = mx.array(runtime.assets.fast_embeddings).astype(mx.float16)
        mx.eval(self._embedding)
        self._compiled = self._params = None

    def reset_frame(self):
        # 单帧内的 KV 是局部变量，下一帧从新的语义向量起步。
        pass

    def close(self):
        self._compiled = self._embedding = None
        self.worker.call(self._model.close)

    def _compile(self, temperature, top_p, top_k):
        def frame(hidden, first, uniforms):
            x = mx.concatenate([hidden, self._embedding[first]]).reshape(1, 2, -1)
            cache = None
            codes = [first[0]]
            for j in range(1, 10):
                h, cache = self._model.forward(x, 0 if j == 1 else j, cache)
                code = _sample(self._model.logits(h), uniforms[j - 1], temperature, top_p, top_k)
                codes.append(code)
                if j < 9:
                    x = self._embedding[code].reshape(1, 1, -1)
            return mx.stack(codes)

        return mx.compile(frame)

    def _generate_codes(
        self, semantic_token, hidden_state, semantic_begin_id, num_codebooks, temperature, top_p, top_k, rng
    ):
        params = temperature, top_p, top_k
        if self._params != params:
            self._compiled = self._compile(*params)
            self._params = params
        first = max(0, min(S2_COUNT - 1, semantic_token - semantic_begin_id))
        hidden = mx.array(hidden_state).astype(mx.float16)
        # 保留同一个会话的随机数序列，避免为每层残差在 CPU 和 GPU 间同步。
        draws = rng.random(num_codebooks - 1).astype("f") if temperature > 0 else np.zeros(9, "f")
        values = self._compiled(hidden[None], mx.array([first], dtype=mx.int32), mx.array(draws))
        return np.asarray(values).astype(np.int64)

    def generate(self, semantic_token, hidden_state, sampler, params):
        return self.worker.call(
            self._generate_codes, semantic_token, hidden_state, S2_START, 10,
            params.temperature if params.do_sample else 0.0, params.top_p, params.top_k, sampler.rng,
        )


class AppleEncoder:
    """仅创建音色时加载参考编码器，码字距离过近时由原图精确选择。"""

    def __init__(self, path, meta, worker):
        self.path = path
        self.meta = meta
        self.worker = worker
        self._closed = False

    def _encode(self, audio):
        if self._closed:
            raise RuntimeError("S2-Pro 参考编码器已关闭")
        # 流中只使用提取好的声码，结束本次编码就释放参考编码器的卷积和码本。
        result = S2Encoder(self.path).encode(audio)
        if result is not None:
            return result
        fallback = S2ProCodecEncoder(self.path, self.meta, backend="cpu")
        try:
            return fallback.encode_audio(audio)
        finally:
            fallback.close()

    def encode_audio(self, audio):
        return self.worker.call(self._encode, audio)

    def close(self):
        self._closed = True


class AppleVocoder:
    """由统一流水线的声码器线程独占。小块也立即出声，不补齐到 21 帧。"""

    def __init__(self, path, meta):
        self.path, self.meta = path, meta
        self.sample_rate = meta.sample_rate
        self._decoder = None
        self._state = {}

    def reset(self, initial_state=None):
        state = dict(initial_state or {})
        tail = state.pop(DECODER_TAIL_CODES_KEY, None)
        self._state = {}
        for spec in self.meta.state_specs:
            name = spec.input_name
            if state:
                if name not in state or state[name].shape != spec.shape:
                    raise ValueError(f"声码器初始状态缺失或形状不符 {name}")
                self._state[name] = np.asarray(state[name], dtype=spec.dtype)
            else:
                self._state[name] = np.zeros(spec.shape, dtype=spec.dtype)
        # 兼容按 21 帧预热的既有音色。尾帧只推进状态，不输出参考音频。
        if tail is not None and tail.size:
            self.decode_chunk(tail.T, frame_offset=0)

    def warmup(self):
        if self._decoder is None:
            self._decoder = S2Codec(self.path)
        self.reset()
        for n in (5, 3, 4):
            self.decode_chunk(np.zeros((n, self.meta.num_codebooks), dtype=np.int64), frame_offset=0)
        self.reset()

    def decode_chunk(self, codes_or_latent, *, frame_offset, is_final=False):
        if self._decoder is None:
            self._decoder = S2Codec(self.path)
        codes = np.asarray(codes_or_latent, dtype=np.int64)
        if codes.ndim != 2 or codes.shape[1] != self.meta.num_codebooks:
            raise ValueError("S2 声码必须为 (T, 10)")
        if not codes.size:
            return np.empty(0, dtype=np.float32)
        if codes.min() < 0 or codes.max() >= S2_COUNT:
            raise ValueError("S2 声码越界")
        parts = []
        window = self.meta.stream_code_frames
        for pos in range(0, len(codes), window):
            block = codes[pos:pos + window]
            audio, self._state = self._decoder.run(
                {"indices_chunk": block.T[None], "valid_frames": np.array([len(block)], dtype=np.int64)},
                self._state,
            )
            parts.append(audio.reshape(-1))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def snapshot_state(self):
        return {
            spec.input_name: np.array(self._state[spec.input_name], dtype=spec.dtype, copy=True)
            for spec in self.meta.state_specs
        }

    def close(self):
        if self._decoder is not None:
            self._decoder.close()
            self._decoder = None
        self._state.clear()
