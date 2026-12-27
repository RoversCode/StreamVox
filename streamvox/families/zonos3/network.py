"""ZONOS3-Mini 单流推理，沿用官方 embedding 模式的延迟码本和 steering 约定。"""

from __future__ import annotations

import re
import time

import numpy as np

from .backbone import Backbone, State
from .sampling import CODEBOOKS, TEXT_PAD, Undelay, sample
from .speaker import SpeakerEncoder
from .vocoder import ZonosVocoder
from .weights import Checkpoint, Ops


class Steering:
    def __init__(self, path):
        f = Checkpoint(path, "zonos3_steer")
        sources = dict(zip(f.meta("set.names"), f.meta("set.sources"), strict=True))
        self.directions = {}
        for i, name in enumerate(f.meta("direction.ids")):
            source = sources[name.split(".", 1)[0]]
            vector = f.array(f"steer.dir.{i}").reshape(-1).copy()
            if vector.size != (192 if source < 0 else 1024):
                raise ValueError(f"控制向量 {name} 形状不匹配")
            self.directions[name] = (source, vector)

    def resolve(self, embedding, controls):
        """音色方向只移动声纹并保持模长，表演方向注入指定的 AttnRes 来源。"""
        moves = {}
        for name, dose in controls.items():
            if dose:
                source, vec = self.directions[name]
                moves[source] = moves.get(source, 0.0) + dose * vec
        if -1 in moves:
            if embedding is None:
                raise ValueError("控制声纹需要提供参考音色")
            moved = embedding + moves.pop(-1)
            embedding = moved * (np.linalg.norm(embedding) / max(np.linalg.norm(moved), 1e-8))
        return embedding, moves


def normalize_text(text, language, normalizer):
    text = " ".join(text.splitlines()).strip()
    if language == "auto":
        language = "cmn" if re.search(r"[一-鿿]", text) else "en_us"
    if normalizer is not None:
        names = {"cmn": "zh", "en_us": "en", "en_gb": "en", "fr_fr": "fr", "pt_br": "pt", "no": "nb"}
        return normalizer.normalize(text, names.get(language, language))
    if language == "cmn" and re.search(r"\d", text):
        import cn2an

        text = cn2an.transform(text, "an2cn")
    return text


class ZonosNetwork:
    providers = ()

    def __init__(self, root, metal, n_ctx):
        self.ops = Ops(metal)
        self.steering = Steering(root / "steer.gguf")
        self.speaker = SpeakerEncoder(root / "spk-encoder.gguf", self.ops)
        self.backbone = Backbone(root / "backbone-ptq.gguf", self.ops, n_ctx)
        self.vocoder = ZonosVocoder(root / "zac-keep2.gguf", self.ops)
        self.normalizer = self._normalizer()

    @staticmethod
    def _normalizer():
        try:
            from zyphra_textnorm import Normalizer
        except ImportError:
            return None
        else:
            return Normalizer()

    def warmup(self):
        if self.ops.metal:
            rows = self.backbone.prompt("好。")
            if len(rows) + 1 <= self.backbone.context:
                state = State()
                self.backbone.forward(rows, state, speaker=np.zeros(192, np.float32))
                self.backbone.forward(rows[-1:], state)

    def generate(self, text, embedding, cancel, *, prompt_latent, prompt_text, options, telemetry=None):
        started = time.perf_counter()
        if prompt_latent is not None or prompt_text is not None:
            raise ValueError("ZONOS3 需要有效声纹")
        lm = self.backbone
        text = normalize_text(text, options["language"], self.normalizer)
        rows = lm.prompt(text, has_speaker=embedding is not None)
        budget = min(options["max_frames"] + CODEBOOKS - 1, lm.context - len(rows) + 1)
        if budget < CODEBOOKS:
            raise ValueError("ZONOS3 上下文不足，请缩短文本或增大 n_ctx")
        speaker, hidden = self.steering.resolve(embedding, options["controls"])
        deltas = {i: self.ops.xp.array(v) for i, v in hidden.items()}
        state = State()
        logits = lm.forward(rows, state, speaker=speaker, buckets=options["condition_buckets"])
        if telemetry is not None:
            telemetry.prefill_ms = (time.perf_counter() - started) * 1000
        rng = np.random.RandomState(options["seed"])
        history = np.empty((budget, CODEBOOKS + 1), dtype=np.int32)
        history[:, -1] = TEXT_PAD
        delay = Undelay()
        for row in rows[-3:]:
            delay.push(row[:-1])
        for i in range(budget):
            if cancel.is_cancelled:
                return
            # 各列提早产生的 EOS 对应参考静音，至少保留一帧生成内容。
            codes = sample(logits, history[:i, :-1], options, rng, block_stop=1 - i)
            history[i, :-1] = codes
            frame = delay.push(codes)
            if frame is not None:
                yield frame
            if delay.finished or i + 1 == budget or cancel.is_cancelled:
                return
            logits = lm.forward(history[i : i + 1], state, deltas=deltas)
