"""Ming-3.0-TTS-0.5B 声纹、续读、自由指令和结构化情感控制。"""

from __future__ import annotations

import json

import numpy as np

from ...assets.prompt_audio import resample_channel
from ..embedding import (
    EMOTIONS,
    EmbeddingFamily,
    _speaker,
    emotion_code,
    integer,
    number,
)

# 字段顺序、键名和空值是 0.5B 模型训练时的输入协议。
TASK_FIELDS = {
    "BASIC": {"speed", "pitch", "volume"},
    "DIALECT": {"dialect"},
    "EMOTION": {"emotion"},
    "IP": {"ip"},
    "VOICE_DESIGN": {"style"},
    "STYLE": {"style"},
}
PLAIN = {"PLAIN", "SEED", "TTS", "MULTILINGUAL", "MULTILINGUAL_TTS"}
LANGUAGES = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "cmn": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "zh-yue": "Chinese",
    "yue": "Chinese",
    "cantonese": "Chinese",
}
LANGUAGES.update({name.lower(): name for name in LANGUAGES.values()})


def _language(value):
    if not isinstance(value, str):
        raise TypeError("language 或 language_id 需要字符串")
    key = value.lower().strip().replace("_", "-")
    if key == "auto":
        return None
    if key not in LANGUAGES:
        raise ValueError(f"不支持的 language {value!r}")
    return LANGUAGES[key]


def caption(controls, schema=None):
    """按训练时的字段顺序和空值布局序列化，方言任务使用英文键名。"""
    values = {
        "speed": ("慢速", "中速", "快速"),
        "pitch": ("低", "中", "高"),
        "volume": ("低", "中", "高"),
        "dialect": ("cantonese", "chuanyu dialect"),
    }
    for name, value in controls.items():
        if name == "emotion":
            code = emotion_code(value)
            if code not in EMOTIONS:
                raise ValueError(f"不支持的 emotion 参数 {value!r}")
            controls[name] = EMOTIONS[code]
        elif name in values:
            if value not in values[name]:
                raise ValueError(f"{name} 的有效值为 {values[name]}")
        elif name not in {"style", "ip"} or not isinstance(value, str) or not value.strip():
            raise ValueError(f"无效的 Ming 控制参数 {name!r}")
    fields = ("dialect", "style", "speed", "pitch", "volume", "emotion")
    en = "dialect" in controls if schema is None else schema == "en"
    keys = (
        ("id", "speaker", *fields)
        if en
        else ("序号", "说话人", "方言", "风格", "语速", "基频", "音量", "情感")
    )
    item = dict(zip(keys, [1, "speaker_1", *(controls.get(key) for key in fields)], strict=True))
    item["BGM"] = dict.fromkeys(("Genre", "Mood", "Instrument", "Theme", "ENV", "SNR"))
    item["ip" if en else "IP"] = controls.get("ip")
    return json.dumps({"audio_sequence": [item]}, ensure_ascii=False)


class MingTTSFamily(EmbeddingFamily):
    model_name = "ming-3.0-tts-0.5b"
    required_backends = ("onnx",)
    stages = ("backbone", "flow", "audio_vae")
    wrappers = (("[", "]"),)
    supports_continuation = True
    supports_multiple_references = True
    modes = ("embedding", "continuation")
    speaker_rate = 16000
    default_max_length = 48
    transition_count = 3

    cuda_stages = stages

    def load_cuda_network(self, root, device, n_ctx):
        from .cuda import CudaMing

        return CudaMing(root, device, n_ctx)

    def load_network(self, root, metal, n_ctx):
        from .network import MingNetwork

        return MingNetwork(root, metal, n_ctx)

    def resolve_mode(self, mode, settings):
        if mode is None and (settings["task"] is not None or settings["transcript"]):
            return "auto"
        return super().resolve_mode(mode, settings)

    def initial_vocoder_state(self, options):
        return {"trim_silence": np.asarray(options["trim_silence"])}

    def voice_inputs(self, runtime, voice, mode, options):
        embedding, _, _ = super().voice_inputs(runtime, voice, mode, options)
        use = options["use_spk_emb"]
        zero = options["use_zero_spk_emb"]
        if use and embedding is None:
            raise ValueError("use_spk_emb=True 需要提供声纹或参考音频")
        if zero and embedding is not None:
            raise ValueError("use_zero_spk_emb=True 时不要同时提供声纹或参考音频")
        latent = transcript = None
        transcript_input = options.pop("transcript")
        if mode == "continuation" or (
            mode == "auto" and (transcript_input or voice.prompt_meta.get("prompt_text"))
        ):
            latent = voice.prompt_arrays.get("prompt_latent")
            transcript = transcript_input or voice.prompt_meta.get("prompt_text")
            if latent is None and transcript_input:
                from ...assets.prompt_audio import compute_prompt_audio_sha256

                pcm = self.stored_audio(voice)
                key = compute_prompt_audio_sha256(pcm, runtime.sample_rate)
                if key not in runtime.reference_cache:
                    value = runtime.call(runtime.network.encode_prompt, pcm)
                    if len(runtime.reference_cache) >= 8:
                        runtime.reference_cache.pop(next(iter(runtime.reference_cache)))
                    runtime.reference_cache[key] = value
                latent = runtime.reference_cache[key]
            if (
                not isinstance(transcript, str)
                or not transcript.strip()
                or not isinstance(latent, np.ndarray)
                or latent.ndim != 2
                or latent.shape[1] != 64
                or not len(latent)
                or not np.isfinite(latent).all()
            ):
                raise ValueError("续读需要同时提供参考语音和准确的 prompt_text")
        if use is False:
            if embedding is not None and latent is None:
                raise ValueError("use_spk_emb=False 时只接受带 prompt_text 的续读或无参考合成")
            embedding = None
        # 保留 3.3 的默认零向量槽，同时允许显式省去整个 speaker 块。
        if embedding is not None:
            slots = 1 if embedding.ndim == 1 else len(embedding)
        else:
            slots = int(zero if zero is not None else use is None)
        options["speaker_slots"] = slots
        return embedding, latent, transcript

    def encode_anchor(self, runtime, pcm):
        audio = resample_channel(pcm, orig_sr=runtime.sample_rate, target_sr=self.speaker_rate)
        embedding = _speaker(runtime.call(runtime.network.speaker, audio))
        return embedding, runtime.call(runtime.network.encode_prompt, pcm)

    def model_options(
        self,
        controls,
        *,
        task=None,
        transcript=None,
        preset=None,
        emotion=None,
        instruction=None,
        instruction_schema=None,
        language="auto",
        language_id=None,
        use_spk_emb=None,
        use_zero_spk_emb=None,
        raw_text=False,
        trim_silence=True,
        cfg=2.0,
        sigma=0.25,
        temperature=0.0,
        flow_steps=10,
    ):
        for name, value in (("use_spk_emb", use_spk_emb), ("use_zero_spk_emb", use_zero_spk_emb)):
            if value is not None and not isinstance(value, bool):
                raise TypeError(f"{name} 必须是布尔值")
        if use_spk_emb and use_zero_spk_emb:
            raise ValueError("use_spk_emb 与 use_zero_spk_emb 不能同时开启")
        if not isinstance(raw_text, bool):
            raise TypeError("raw_text 必须是布尔值")
        if not isinstance(trim_silence, bool):
            raise TypeError("trim_silence 必须是布尔值")
        if transcript is not None and (not isinstance(transcript, str) or not transcript.strip()):
            raise ValueError("prompt_text 应为完整转写")
        if task is not None:
            if not isinstance(task, str):
                raise TypeError("task 需要字符串")
            task = task.strip().upper().replace("-", "_")
            if task not in TASK_FIELDS and task not in PLAIN and task != "FREEFORM":
                raise ValueError(f"Ming-3.0-TTS-0.5B 不支持 task={task!r}")
        if instruction_schema not in (None, "zh", "en"):
            raise ValueError("instruction_schema 只能是 zh 或 en")
        if preset is not None:
            if "ip" in controls:
                raise ValueError("preset 和 controls.ip 只能指定一个")
            controls["ip"] = preset
        if emotion is not None:
            if "emotion" in controls:
                raise ValueError("请只指定一个 emotion")
            controls["emotion"] = emotion
        if task in TASK_FIELDS and (not controls or not controls.keys() <= TASK_FIELDS[task]):
            raise ValueError(f"{task} 需要 controls 中的 {sorted(TASK_FIELDS[task])}")
        if (task in PLAIN or task == "FREEFORM") and controls:
            raise ValueError(f"{task} 不接受结构化 controls")
        if instruction is not None:
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("instruction 需要非空文本")
            if controls:
                raise ValueError("自由 instruction 与结构化 controls / emotion 不能同时设置")
            instruction = instruction.strip()
        if task == "FREEFORM" and not instruction:
            raise ValueError("FREEFORM 需要非空 instruction")
        target = _language(language)
        if language_id is not None:
            explicit = _language(language_id)
            if target and target != explicit:
                raise ValueError("language 与 language_id 不一致")
            target = explicit
        if task in ("MULTILINGUAL", "MULTILINGUAL_TTS") and not target:
            raise ValueError("MULTILINGUAL 需要 language_id 或 language")
        prompt = "Please generate speech based on the following description.\n"
        if (
            target
            and "dialect" not in controls
            and (language_id is not None or task is not None or target not in ("English", "Chinese"))
        ):
            prompt += f"Target language: {target}.\n"
        return {
            "task": task,
            "transcript": transcript,
            "prompt": prompt,
            "raw_text": raw_text,
            "trim_silence": trim_silence,
            "use_spk_emb": use_spk_emb,
            "use_zero_spk_emb": use_zero_spk_emb,
            "anchor_first": task in ("STYLE", "VOICE_DESIGN", "FREEFORM")
            or (task is None and ("style" in controls or instruction is not None)),
            "instruction": caption(controls, instruction_schema) if controls else instruction,
            "cfg": number("cfg", cfg, 0, 10),
            "sigma": number("sigma", sigma, 0, 2),
            "temperature": number("temperature", temperature, 0, 5),
            "flow_steps": integer("flow_steps", flow_steps, 1, 100),
        }
