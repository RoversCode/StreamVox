"""ZONOS3-Mini GGUF，声纹条件与分层方向向量控制。"""

from __future__ import annotations

from ..embedding import EmbeddingFamily, emotion_code, integer, number

LANGUAGES = frozenset(
    [
        "en_us",
        "en_gb",
        "fr_fr",
        "de",
        "es",
        "it",
        "pt_br",
        "ja",
        "cmn",
        "ko",
        "ar",
        "bn",
        "bg",
        "cs",
        "da",
        "nl",
        "fi",
        "ka",
        "el",
        "gu",
        "he",
        "hi",
        "hu",
        "id",
        "kn",
        "ms",
        "ml",
        "mr",
        "no",
        "or",
        "pl",
        "pa",
        "ro",
        "ru",
        "sk",
        "sv",
        "tl",
        "ta",
        "te",
        "th",
        "tr",
        "uk",
        "ur",
        "vi",
    ]
)

DIRECTIONS = frozenset(
    [
        "identity.gender",
        "identity.age",
        "pitch.pitch",
        "pitch.pitch_range",
        "accents_en.british",
        "accents_en.american",
        "accents_en.scottish",
        "accents_en.irish",
        "accents_en.australian",
        "accents_en.indian",
        "accents_en.welsh",
        "accents_l1.hin",
        "accents_l1.spa",
        "accents_l1.fra",
        "accents_l1.por",
        "accents_l1.deu",
        "accents_l1.vie",
        "accents_l1.pol",
        "mandarin.cmn",
        "mandarin_hidden.cmn",
        "texture.deep",
        "texture.shrill",
        "texture.husky",
        "texture.raspy",
        "texture.soft",
        "texture.authoritative",
        "room.clean",
        "delivery.whisper",
        "delivery.loud",
        "delivery.tempo",
        "delivery.pitch",
        "delivery.conversational",
        "expressive.expressive",
        "disfluency.disfluent",
        "mood.valence",
        "mood.arousal",
        "mood.dominance",
        "mood.loudness",
        "mood.tempo",
        "mood.clarity",
        "mood.articulation",
        "emotions.angry",
        "emotions.sad",
        "emotions.happy",
        "emotions.fearful",
        "emotions.disgusted",
        "emotions.surprised",
        "emotions.adoring",
        "emotions.confused",
        "emotions.content",
        "emotions.cute",
        "emotions.desirous",
        "emotions.disappointed",
        "emotions.distressed",
        "emotions.embarrassed",
        "emotions.ecstatic",
        "emotions.guilty",
        "emotions.interested",
        "emotions.pained",
        "emotions.proud",
        "emotions.realizing",
        "emotions.relieved",
        "emotions.serene",
        "emotions.scared",
        "emphasis_nv_nodur.emphasis",
    ]
)


class Zonos3MiniFamily(EmbeddingFamily):
    model_name = "zonos3-mini-gguf"
    stages = ("speaker_encoder", "backbone", "codec")
    wrappers = (("[", "]"),)
    default_first_chunk = 2

    cuda_stages = stages

    def load_cuda_network(self, root, device, n_ctx):
        from .cuda import CudaZonos

        return CudaZonos(root / "gguf", device, n_ctx)

    def load_network(self, root, metal, n_ctx):
        from .network import ZonosNetwork

        return ZonosNetwork(root / "gguf", metal, n_ctx)

    def initial_frames(self, options):
        # 9 帧扣掉 ZAC 的右侧延迟后，已覆盖最多 450 ms 的裁剪和 80 ms 的保留区。
        return 9 if options["trim_leading_silence"] else self.default_first_chunk

    def initial_vocoder_state(self, options):
        import numpy as np

        return {"trim_leading_silence": np.asarray(options["trim_leading_silence"])}

    def model_options(
        self,
        controls,
        *,
        emotion=None,
        language="auto",
        speaker_mode="embedding",
        trim_leading_silence=True,
        condition_buckets=None,
        temperature=0.75,
        top_k=80,
        top_p=0.69,
        min_p=0.0,
        repetition_penalty=2.4,
        repetition_window=96,
        repetition_codebooks=6,
    ):
        if not isinstance(trim_leading_silence, bool):
            raise TypeError("trim_leading_silence 必须是布尔值")
        if speaker_mode != "embedding":
            raise ValueError("ZONOS3-Mini 当前使用 speaker_mode='embedding'")
        if condition_buckets is not None and not isinstance(condition_buckets, dict):
            raise TypeError("condition_buckets 必须是字典")
        buckets = dict(condition_buckets or {})
        sizes = {"speaking_rate": 30, "loudness": 10, "fmax": 10}
        for key, value in buckets.items():
            if key not in sizes:
                raise ValueError(f"不支持的条件 {key!r}")
            integer(key, value, 0, sizes[key] - 1)
        if not isinstance(language, str):
            raise TypeError("language 必须是字符串")
        language = language.lower().replace("-", "_")
        language = {"zh": "cmn", "zh_cn": "cmn", "en": "en_us"}.get(language, language)
        if language != "auto" and language not in LANGUAGES:
            raise ValueError(f"不支持的 language {language!r}")
        if emotion is not None:
            emotion = emotion_code(emotion)
            key = f"emotions.{emotion}"
            if key in controls:
                raise ValueError(f"请只指定一个 {key}")
            if emotion != "neutral":
                controls[key] = 4.0 if emotion == "sad" else 2.5
        for name, dose in controls.items():
            if name not in DIRECTIONS:
                raise ValueError(f"不支持的 ZONOS3 方向 {name!r}")
            controls[name] = number(name, dose, -10, 10)
        return {
            "trim_leading_silence": trim_leading_silence,
            "controls": controls,
            "language": language,
            "condition_buckets": buckets,
            "temperature": number("temperature", temperature, 0, 5),
            "top_k": integer("top_k", top_k, 0, 4097),
            "top_p": number("top_p", top_p, 0, 1),
            "min_p": number("min_p", min_p, 0, 1),
            "repetition_penalty": number("repetition_penalty", repetition_penalty, 1, 10),
            "repetition_window": integer("repetition_window", repetition_window, 0, 2000),
            "repetition_codebooks": integer("repetition_codebooks", repetition_codebooks, 0, 10),
        }
