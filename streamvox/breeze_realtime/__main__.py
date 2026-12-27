"""Local CLI. Standard output is reserved for PCM in streaming mode."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
import wave

import numpy as np

from . import MANDARIN_INSTRUCTION, build, open_engine


def write_stream(chunks, sink):
    """Send signed little-endian 16-bit mono PCM to a binary stream or WAV file."""
    samples = 0
    for chunk in chunks:
        x = np.asarray(chunk)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("声码器输出不是有效的单声道音频")
        # Match the PCM16 conversion used by libsndfile, including negative samples.
        payload = np.floor(np.clip(x * 32768.0, -32768, 32767)).astype("<i2").tobytes()
        if isinstance(sink, wave.Wave_write):
            sink.writeframesraw(payload)
        else:
            sink.write(payload)
            sink.flush()
        samples += x.size
    if not samples:
        raise ValueError("没有生成有效音频")
    return samples


def _write_wav(chunks, path, rate):
    # Exclusive creation also protects against a destination appearing during warmup.
    out = path.open("xb")
    try:
        with out, wave.open(out, "wb") as writer:
            writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            return write_stream(chunks, writer)
    except BaseException:
        # Windows requires the underlying file handle to close before removal.
        path.unlink(missing_ok=True)
        raise


def messages(read=input):
    """A single model stays warm until the user closes the local session."""
    while True:
        try:
            text = read("朗读 › ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text == "/quit":
            return
        if text:
            yield text


def _play(engine, text, options, player):
    command = [
        player,
        "-autoexit",
        "-nodisp",
        "-loglevel",
        "error",
        "-probesize",
        "32",
        "-analyzeduration",
        "1",
        "-f",
        "s16le",
        "-sample_rate",
        str(engine.sample_rate),
        "-ch_layout",
        "mono",
        "-i",
        "pipe:0",
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            with closing(engine.stream(text, **options)) as chunks, process.stdin as sink:
                write_stream(chunks, sink)
            if process.wait() != 0:
                raise RuntimeError("ffplay 播放失败")
        except BaseException:
            if process.poll() is None:
                process.kill()
            raise


def _arguments(p):
    p.add_argument("--model", type=Path, help="实时版目录")
    p.add_argument("--voice-dir", type=Path, help="包含 breeze-tts-2-gguf 子目录的音色库")
    p.add_argument("--voice", help="已保存的 Breeze 参考音色 ID")
    p.add_argument("--seed", type=int, default=42)
    guide = p.add_mutually_exclusive_group()
    guide.add_argument("--instruction", default="", help="自定义语气或音色指令")
    guide.add_argument(
        "--mandarin",
        dest="instruction",
        action="store_const",
        const=MANDARIN_INSTRUCTION,
        help="使用普通话朗读引导，适合英文音色读中文",
    )
    p.add_argument("--cfg-scale", type=float, default=1.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description="StreamVox 24k Realtime Apple • 基于 Breeze TTS 2 的 Mac 实时版")
    actions = parser.add_subparsers(dest="action", required=True)
    convert = actions.add_parser("build", help="从本地 Apple BF16 原版导出，保留原版")
    convert.add_argument("--source", type=Path, required=True)
    convert.add_argument("--output", type=Path, help="新模型目录，默认使用独立的 SDK 实时版目录")
    say = actions.add_parser("say", help="使用已导出的实时版合成")
    say.add_argument("text", help="要朗读的句子")
    live = actions.add_parser("live", help="连续输入句子，使用 ffplay 边合成边朗读")
    _arguments(say)
    _arguments(live)
    output = say.add_mutually_exclusive_group(required=True)
    output.add_argument("--wav", type=Path, help="保存为新 WAV 文件")
    output.add_argument("--pcm", action="store_true", help="逐包输出 24 kHz 单声道 s16le，日志走标准错误")
    args = parser.parse_args(argv)
    if args.action == "build":
        print(build(args.source, args.output))
        return
    if args.action == "say":
        if not args.text.strip():
            parser.error("文本不能为空")
        if args.pcm and sys.stdout.isatty():
            parser.error("请将 --pcm 管道连接至播放器或重定向到文件")
        if args.wav and (args.wav.is_symlink() or args.wav.exists()):
            raise FileExistsError(args.wav)
    else:
        player = shutil.which("ffplay")
        if player is None:
            parser.error("live 需要 ffplay。可使用 say --wav 生成音频文件。")
    if args.cfg_scale != 1.0 and not args.instruction:
        parser.error("指定非默认的 --cfg-scale 需要同时指定 --instruction")
    options = dict(
        voice=args.voice,
        seed=args.seed,
        cfg_scale=args.cfg_scale,
        instruction=args.instruction,
        first_chunk_frames=1,
        chunk_frames=1,
    )
    before = perf_counter()
    with open_engine(args.model, voice_store_dir=args.voice_dir) as engine:
        if args.voice:
            engine.preload_voice(args.voice)
        start = perf_counter()
        if args.action == "live":
            print("StreamVox 24k Realtime Apple 已就绪。每行输入一句，按回车播放，输入 /quit 退出。")
            for text in messages():
                try:
                    _play(engine, text, options, player)
                except KeyboardInterrupt:
                    print("已停止本句。")
                except ValueError as error:
                    print(error, file=sys.stderr)
            return
        with closing(engine.stream(args.text, **options)) as chunks:
            samples = (
                write_stream(chunks, sys.stdout.buffer)
                if args.pcm
                else _write_wav(chunks, args.wav, engine.sample_rate)
            )
        elapsed = perf_counter() - start
        seconds = samples / engine.sample_rate
        print(
            json.dumps(
                {
                    "load_and_prepare_s": round(start - before, 3),
                    "audio_s": round(seconds, 3),
                    "first_chunk_ms": round(engine.last_telemetry.first_chunk_ms, 2),
                    "elapsed_s": round(elapsed, 3),
                    "rtf": round(elapsed / seconds, 4),
                }
            ),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
