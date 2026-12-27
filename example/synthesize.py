"""使用自行准备的参考音频或本地 VoiceBundle，逐块合成并保存单声道 WAV。"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path


def main() -> int:
    """解析命令行输入，准备音色资产并保存流式合成结果。

    Returns:
        合成成功时返回零；输入无效或运行失败时抛出异常。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3-tts-clone-0.6b-gguf", help="模型名或本地 bundle 目录。")
    parser.add_argument(
        "--variant", choices=("auto", "original", "realtime"), default="auto",
        help="auto 保留指定版本。Breeze TTS 2 可选 original 原版或 realtime Apple Silicon 实时版。",
    )
    parser.add_argument("--voice-bundle", type=Path, default=None, help="可选本地 VoiceBundle v2 目录（支持 L1/L2 LoRA/混合音色）。")
    parser.add_argument("--reference-audio", type=Path, default=None, help="自行准备且有权使用的参考音频。")
    parser.add_argument("--reference-text", default="", help="参考语音的转写。ZONOS3 和 Ming 声纹模式可省略，Ming 续读需要。")
    parser.add_argument("--mode", choices=("embedding", "reference", "continuation"),
                        help="声纹、ZONOS3 原声参考或 Ming 续读。")
    parser.add_argument("--preset", help="ZONOS3 预设名或 Ming 内置角色，如 Meilin 或 灵楷。")
    parser.add_argument("--task", help="Ming 任务，如 VOICE_DESIGN、FREEFORM、IP。")
    parser.add_argument("--instruction", help="Ming 的自由指令。")
    parser.add_argument("--text", required=True, help="需要合成的文本。")
    parser.add_argument("--output", type=Path, default=Path("output.wav"), help="输出 WAV 文件路径。")
    parser.add_argument("--device", default="auto", help="auto、cpu、gpu 或 gpu:设备编号。")
    parser.add_argument("--llama-backend", choices=("cpu", "cuda", "vulkan", "metal"), default=None)
    parser.add_argument("--onnx-provider", choices=("cpu", "directml", "cuda", "tensorrt"), default=None)
    parser.add_argument(
        "--precision", choices=("lossless", "strict_fp32", "native_bf16", "apple_mixed"),
        default=None, help="原生 Apple Silicon 默认使用 apple_mixed，其他平台默认使用 lossless。",
    )
    parser.add_argument("--stream-kwargs-json", default="{}", help="模型私有合成参数的 JSON 对象。")
    args = parser.parse_args()

    if not args.text.strip():
        parser.error("目标文本不能为空。")
    if args.output.suffix.lower() != ".wav":
        parser.error("输出文件必须使用 .wav 扩展名。")
    if args.voice_bundle is None:
        from streamvox.variants import canonical_model_id

        model = canonical_model_id(args.model)
        if (Path(args.model) / "manifest.json").is_file():
            from streamvox.assets.model_bundle import load_local_manifest
            model = load_local_manifest(args.model).get("model")
        embedding_model = model in {"zonos3-mini-gguf", "ming-3.0-tts-0.5b"}
        if args.reference_audio is None:
            if not embedding_model or args.reference_text.strip():
                parser.error("请通过 --reference-audio 指定参考音频文件。")
        elif not args.reference_audio.is_file():
            parser.error("参考音频文件不存在。")
        elif args.reference_audio.resolve() == args.output.resolve():
            parser.error("输出路径不能覆盖参考音频。")
        elif not args.reference_text.strip() and not embedding_model:
            parser.error("使用该模型克隆时，--reference-text 不能为空。")
    elif not args.voice_bundle.is_dir():
        parser.error("指定的 --voice-bundle 目录不存在。")

    try:
        stream_kwargs = json.loads(args.stream_kwargs_json)
    except json.JSONDecodeError as exc:
        parser.error(f"合成参数不是有效的 JSON：{exc}")
    if not isinstance(stream_kwargs, dict):
        parser.error("--stream-kwargs-json 必须是 JSON 对象。")
    for key in ("mode", "preset", "task", "instruction"):
        value = getattr(args, key)
        if value is not None:
            if key in stream_kwargs:
                parser.error(f"请只提供一次 {key}。")
            stream_kwargs[key] = value
    if stream_kwargs.get("preset") is not None and (args.reference_audio or args.voice_bundle):
        parser.error("预设、参考录音和本地音色包只能选择一种。")
    if {"text", "voice"}.intersection(stream_kwargs):
        parser.error("text 和 voice 由示例本身提供，请勿在 JSON 参数中重复指定。")

    # 帮助和输入检查不需要加载模型依赖，避免查看用法时触发运行环境初始化。
    import soundfile as sf
    from streamvox import TTSEngine

    with TTSEngine(
        model=args.model,
        variant=args.variant,
        device=args.device,
        precision=args.precision,
        llama_backend=args.llama_backend,
        onnx_provider=args.onnx_provider,
    ) as engine:
        if args.voice_bundle is not None:
            voice = engine.register_voice(args.voice_bundle)
            engine.preload_voice(voice)
        elif args.reference_audio is not None:
            creation = {}
            if model == "zonos3-mini-gguf" and stream_kwargs.get("speaker_mode",stream_kwargs.get("mode")) == "reference":
                creation["speaker_mode"] = "reference"
            voice = engine.create_voice(
                voice_id="example_voice",
                audio_path=str(args.reference_audio),
                prompt_text=args.reference_text or None,
                persist=False,
                **creation,
            )
        else:
            voice = None
        args.output.parent.mkdir(parents=True, exist_ok=True)
        samples_written = 0
        # 逐块写入，避免为较长文本在内存中保存全部音频。
        with closing(engine.stream(text=args.text, voice=voice, **stream_kwargs)) as chunks:
            with sf.SoundFile(
                args.output,
                mode="w",
                samplerate=engine.sample_rate,
                channels=1,
                subtype="PCM_16",
            ) as output:
                for chunk in chunks:
                    output.write(chunk.reshape(-1))
                    samples_written += chunk.size
        if samples_written == 0:
            raise RuntimeError("本次合成没有生成音频，请检查模型日志和输入。")
        print(f"已保存：{args.output.resolve()}，采样点数：{samples_written}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
