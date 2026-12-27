"""Ming-3.0-TTS-0.5B 声纹、续读、自由指令和结构化情感控制。"""

from __future__ import annotations

import json

from ..embedding import EMOTIONS, EmbeddingFamily, emotion_code, integer, number


def caption(controls):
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
    en = "dialect" in controls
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

    def model_options(
        self,
        controls,
        *,
        emotion=None,
        instruction=None,
        language="auto",
        cfg=2.0,
        sigma=0.25,
        temperature=0.0,
        flow_steps=10,
    ):
        languages = {"ja": "Japanese", "ko": "Korean", "de": "German", "fr": "French", "es": "Spanish"}
        prompt = "Please generate speech based on the following description.\n"
        if language in languages:
            prompt += f"Target language: {languages[language]}.\n"
        elif language not in ("auto", "zh", "en", "cmn"):
            raise ValueError(f"不支持的 language {language!r}")
        if emotion is not None:
            if "emotion" in controls:
                raise ValueError("请只指定一个 emotion")
            controls["emotion"] = emotion
        if instruction is not None:
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("instruction 需要非空文本")
            if controls:
                raise ValueError("自由 instruction 与结构化 controls / emotion 不能同时设置")
        return {
            "prompt": prompt,
            "instruction": caption(controls) if controls else instruction,
            "cfg": number("cfg", cfg, 0, 10),
            "sigma": number("sigma", sigma, 0, 2),
            "temperature": number("temperature", temperature, 0, 5),
            "flow_steps": integer("flow_steps", flow_steps, 1, 100),
        }
