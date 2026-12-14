"""StreamVox 离线最大效果资产转换统一 CLI。

示例：
    python -m tools.convert_assets.cli moss-to-gguf --source <moss_dir> --output <out_dir> --precision f16 --verify
    python -m tools.convert_assets.cli split-gguf-heads --input <depth.gguf> --output-dir <out_dir> --target breeze_depth --verify
    python -m tools.convert_assets.cli onnx-cuda-bf16 --input <locdit.onnx> --output <locdit.cuda_bf16.onnx> --verify
    python -m tools.convert_assets.cli pack-breeze --source <breeze_dir> --output <packed_dir> --verify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .moss_onnx_to_gguf import convert_moss_onnx_to_gguf
from .onnx_cuda_bf16 import convert_onnx_to_cuda_bf16
from .pack_breeze_weights import pack_breeze_bundle
from .split_gguf_heads import split_gguf_heads


def build_parser() -> argparse.ArgumentParser:
    """构建离线资产转换工具集的命令行解析器。

    Returns:
        配置好全部 4 个子命令的 `argparse.ArgumentParser`。
    """
    parser = argparse.ArgumentParser(
        prog="python -m tools.convert_assets.cli",
        description="StreamVox 最大效果离线资产转换工具集（零额外第三方依赖）。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    moss = sub.add_parser(
        "moss-to-gguf",
        help="将本机 MOSS-TTS-Nano ONNX 转换为 llama.cpp b8683 starcoder2 GGUF + 外置 safetensors。",
    )
    moss.add_argument("--source", type=Path, required=True, help="源 MOSS ONNX 目录。")
    moss.add_argument("--output", type=Path, required=True, help="转换产物输出目录。")
    moss.add_argument("--precision", choices=("f16", "q8_0", "f32"), default="f16", help="GGUF 2D 权重精度。")
    moss.add_argument("--head-dtype", choices=("fp32", "fp16"), default="fp32", help="外置嵌入与头精度。")
    moss.add_argument("--global-ctx", type=int, default=4096, help="global.gguf 上下文长度。")
    moss.add_argument("--local-ctx", type=int, default=64, help="local.gguf 上下文长度。")
    moss.add_argument("--min-cos-sim", type=float, default=None, help="数值校验余弦相似度门禁。")
    moss.add_argument("--verify", action="store_true", help="转换后自动执行 ONNX vs llama.cpp 数值对拍。")

    split = sub.add_parser(
        "split-gguf-heads",
        help="对 S2-Pro Slow / Qwen3 Predictor / Breeze Depth 执行原始块字节零损拆头。",
    )
    split.add_argument("--input", type=Path, required=True, help="源 GGUF 文件路径。")
    split.add_argument("--output-dir", type=Path, required=True, help="瘦身 GGUF 与外置头输出目录。")
    split.add_argument(
        "--target",
        choices=("s2_pro_slow", "qwen3_predictor", "breeze_depth"),
        required=True,
        help="目标拆头策略。",
    )
    split.add_argument("--tokenizer", type=Path, default=None, help="可选 tokenizer.json 路径（s2_pro_slow 用）。")
    split.add_argument(
        "--external-dtype",
        choices=("raw", "fp16", "fp32"),
        default="raw",
        help="外置权重格式：raw 保持原始 GGML 块字节零损，fp16/fp32 反量化。",
    )
    split.add_argument("--verify", action="store_true", help="转换后自动使用 llama.cpp b8683 加载与对拍。")

    bf16 = sub.add_parser(
        "onnx-cuda-bf16",
        help="为 VoxCPM2 / Breeze ONNX 生成遵循 ORT 1.21.1 CUDA 白名单的 *.cuda_bf16.onnx 变体。",
    )
    bf16.add_argument("--input", type=Path, required=True, help="源 FP32 ONNX 路径。")
    bf16.add_argument("--output", type=Path, required=True, help="目标 CUDA BF16 ONNX 输出路径。")
    bf16.add_argument("--no-fuse-rmsnorm", action="store_true", help="关闭 5 算子 RMSNorm 融合替换。")
    ext_group = bf16.add_mutually_exclusive_group()
    ext_group.add_argument("--external-data", action="store_true", help="强制写出独立 .data 外部权重文件。")
    ext_group.add_argument("--inline-data", action="store_true", help="强制内联全部权重到单 .onnx 文件。")
    bf16.add_argument("--min-matmul-elements", type=int, default=1024, help="BF16 化的 MatMul 最小元素阈值。")
    bf16.add_argument("--min-cos-sim", type=float, default=0.999, help="CUDA 数值对拍余弦相似度门禁。")
    bf16.add_argument("--verify", action="store_true", help="转换后在 ORT CUDA EP 上实测建图与对拍。")

    pack = sub.add_parser(
        "pack-breeze",
        help="合并 Breeze 290 个零散外部权重为 2 个连续文件并生成 ModelBundle v2 manifest.json。",
    )
    pack.add_argument("--source", type=Path, required=True, help="源 Breeze 模型包根目录。")
    pack.add_argument("--output", type=Path, required=True, help="打包后输出目录。")
    pack.add_argument("--include-offline-assets", action="store_true", help="保留非运行期大文件并标 offline_only。")
    pack.add_argument("--alignment", type=int, default=64, help="外部权重起始偏移字节对齐粒度。")
    pack.add_argument("--verify", action="store_true", help="逐张量校验 290 个权重 SHA256 字节等价。")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """离线资产转换 CLI 主入口。

    Args:
        argv: 可选命令行参数列表；为 None 时读取 `sys.argv[1:]`。

    Returns:
        进程退出码（0 表示成功）。
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "moss-to-gguf":
        result = convert_moss_onnx_to_gguf(
            args.source,
            args.output,
            precision=args.precision,
            head_dtype=args.head_dtype,
            global_context_length=args.global_ctx,
            local_context_length=args.local_ctx,
            verify=args.verify,
            min_cos_sim=args.min_cos_sim,
        )
    elif args.command == "split-gguf-heads":
        result = split_gguf_heads(
            args.input,
            args.output_dir,
            target=args.target,
            tokenizer_path=args.tokenizer,
            external_dtype=args.external_dtype,
            verify=args.verify,
        )
    elif args.command == "onnx-cuda-bf16":
        ext_flag: bool | None = None
        if args.external_data:
            ext_flag = True
        elif args.inline_data:
            ext_flag = False
        result = convert_onnx_to_cuda_bf16(
            args.input,
            args.output,
            fuse_rmsnorm=not args.no_fuse_rmsnorm,
            external_data=ext_flag,
            min_matmul_elements=args.min_matmul_elements,
            verify=args.verify,
            min_cos_sim=args.min_cos_sim,
        )
    elif args.command == "pack-breeze":
        result = pack_breeze_bundle(
            args.source,
            args.output,
            include_offline_assets=args.include_offline_assets,
            alignment=args.alignment,
            verify=args.verify,
        )
    else:
        parser.error(f"未知子命令：{args.command}")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
