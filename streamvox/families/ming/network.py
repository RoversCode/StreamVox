"""Ming 3.0 dense 0.5B。保持声纹槽位、音频续读和目标文本三种条件相互独立。"""

from __future__ import annotations

import json
import time

import numpy as np
from tokenizers import Tokenizer

from .flow import Flow, Noise
from .speaker import SpeakerEncoder
from .transformer import Qwen
from .vocoder import MingVocoder
from .weights import Weights


def prompt_ids(encode, prompt, text, instruction, prompt_text, patch_count, *, speakers=1):
    """逐字段编码，避免 BPE 跨越训练样本中独立编码的边界。"""
    ids = encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
    ids += encode("<|im_start|>user\n") + encode(prompt)
    positions = []
    for index in range(speakers):
        ids += encode(f"  speaker_{index + 1}:") + encode("<|vision_start|>")
        positions.append(len(ids))
        ids += encode("<|vision_pad|>") + encode("<|vision_end|>\n")
    speaker_index = positions[0] if speakers == 1 else (positions or None)
    ids += encode(" Text input:\n")
    if patch_count:
        ids += encode(prompt_text)
    ids += encode(text) + encode("<|im_end|>\n") + encode("<|im_start|>assistant\n")
    if instruction:
        ids += encode(instruction) + encode("<|im_end|>")
    ids += encode("<audio>") + [151705] * patch_count
    return ids, speaker_index


class MingNetwork:
    def __init__(self, root, metal, n_ctx):
        cfg = json.loads((root / "config.json").read_text("utf-8"))
        if (
            cfg.get("model_type") != "dense"
            or cfg["llm_config"]["hidden_size"] != 896
            or cfg["audio_tokenizer_config"]["sample_rate"] != 44100
            or cfg["ditar_config"]["patch_size"] != 1
        ):
            raise ValueError("需要 Ming-3.0-TTS-0.5B dense 检查点")
        self.context = n_ctx or 512
        if self.context > 512:
            raise ValueError("Ming-3.0-TTS-0.5B 的上下文上限为 512")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        for name, code in {"<|vision_pad|>": 151654, "<audioPatch>": 151705, "<audio>": 151706}.items():
            if self.tokenizer.token_to_id(name) != code:
                raise ValueError("Ming 分词器与模型不匹配")
        self.speaker = SpeakerEncoder(root / "campplus.onnx")
        self.providers = tuple(self.speaker.session.get_providers())
        self.w = Weights.load(root / "model.safetensors", metal)
        self.backbone = Qwen(self.w, "model.model")
        self.flow = Flow(self.w)
        self.vocoder = MingVocoder(self.w)

    def warmup(self):
        if self.w.metal:
            xp = self.w.xp
            zeros = xp.zeros((1, 1, 64), dtype=self.w.dtype)
            h = self.backbone(self.flow.project(zeros))
            xp.eval(
                self.flow.sample(
                    h, zeros, self.flow.schedule(1), Noise(self.w, 0), cfg=2.0, sigma=0.25, temperature=0.0
                )
            )

    def _prompt_transformer(self, prefix, x, layers=24):
        return Qwen(self.w, prefix, layers=layers, window=64)(x)

    def encode_prompt(self, pcm):
        """以 12.5 Hz 编码参考语音，左补齐保留续读位置的真实末帧。"""
        w, xp = self.w, self.w.xp
        pcm = np.pad(pcm, (-len(pcm) % 3528, 0))
        if len(pcm) // 3528 >= self.context:
            raise ValueError("参考音频过长，已超出 Ming 的上下文容量")
        x = xp.array(pcm.reshape(1, -1, 882), dtype=w.dtype)
        x = w.linear("audio.encoder.fc2", w.linear("audio.encoder.fc1", x))
        x = self._prompt_transformer("audio.encoder.encoder", x)
        x = x.reshape(-1, 4, 896)
        cls = xp.broadcast_to(w["audio.encoder.cls_embed"], (len(x), 1, 896))
        x = xp.concatenate((x, cls), axis=1).reshape(1, -1, 896)
        x = self._prompt_transformer("audio.encoder.aggregator", x, layers=4)[:, 4::5]
        mean, logvar = xp.split(w.linear("audio.encoder.fc3", x).transpose(0, 2, 1), 2, axis=1)
        # 每次从同一条录音建音色都使用相同的后验采样，与合成 seed 无关。
        std = xp.exp(0.5 * xp.clip(logvar, -30, 20))
        latent = mean + std * Noise(w, 94).draw(mean.shape)
        return w.as_numpy(latent[0].T)

    def _tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def inputs(self, text, embedding, prompt_latent, prompt_text, options):
        w, xp = self.w, self.w.xp
        n = 0 if prompt_latent is None else len(prompt_latent)
        ids, pos = prompt_ids(
            self._tokens,
            options["prompt"],
            text,
            options["instruction"],
            prompt_text,
            n,
            speakers=options.get("speaker_slots", 1),
        )
        if len(ids) >= self.context:
            raise ValueError(
                f"Ming 输入已占用 {len(ids)} 个位置，上限 {self.context}，请缩短文本、指令或参考音频"
            )
        word = w.words(ids[: len(ids) - n])[None]
        parts = []
        start = 0
        if pos is not None:
            positions = pos if isinstance(pos, list) else [pos]
            if embedding is None:
                spk = xp.zeros((1, 1, 896), dtype=w.dtype)
            else:
                spk = w.linear("spk_head", xp.array(embedding).reshape(len(positions), 192)).astype(
                    w.dtype
                )[None]
            for i, position in enumerate(positions):
                parts.extend((word[:, start:position], spk[:, i : i + 1]))
                start = position + 1
        parts.append(word[:, start:])
        history = xp.zeros((1, 1, 64), dtype=w.dtype)
        if n:
            latent = xp.array(prompt_latent, dtype=w.dtype)[None]
            parts.append(self.flow.project(latent))
            history = latent[:, -1:]
        return xp.concatenate(parts, axis=1), history

    def generate(self, text, embedding, cancel, *, prompt_latent, prompt_text, options, telemetry=None):
        started = time.perf_counter()
        x, history = self.inputs(text, embedding, prompt_latent, prompt_text, options)
        state = {}
        budget = min(options["max_frames"], self.context - x.shape[1])
        rng = Noise(self.w, options["seed"])
        schedule = self.flow.schedule(options["flow_steps"])
        for step in range(budget):
            if cancel.is_cancelled:
                return
            if step > 24 and self.vocoder.silence is not None and self.vocoder.silence.exhausted:
                return
            h = self.backbone(x, state)[:, -1:]
            if step == 0 and telemetry is not None:
                if self.w.metal:
                    self.w.xp.eval(h)
                telemetry.prefill_ms = (time.perf_counter() - started) * 1000
            if self.w.metal and step:
                # 让已排好的语言模型计算与下一帧流匹配的 CPU 调度重叠。
                self.w.xp.async_eval(h)
            history = self.flow.sample(
                h,
                history,
                schedule,
                rng,
                cfg=options["cfg"],
                sigma=options["sigma"],
                temperature=options["temperature"],
            )
            stop = self.w.linear("stop_head", h)
            if self.w.metal:
                self.w.xp.eval(history, stop)
            yield self.w.as_numpy(history[0, 0])
            if step > 3 and bool(stop[0, 0, 1] > stop[0, 0, 0]):
                return
            x = self.flow.project(history)
