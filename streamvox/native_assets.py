"""从固定公开归档准备可再分发的三后端原生库。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import platform
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile


LLAMA_COMMIT = "d0a6dfeb28a09831d904fc4d910ddb740da82834"
LLAMA_TAG = "b8683"


@dataclass(frozen=True, slots=True)
class NativeArchive:
    """记录不可漂移的公开原生资产。

    Args:
        filename: 缓存文件名。
        url: 官方发行下载地址。
        sha256: 归档内容摘要。
    """

    filename: str
    url: str
    sha256: str


LLAMA_ARCHIVES = (
    NativeArchive("llama-b8683-bin-win-cuda-12.4-x64.zip",
                  "https://github.com/ggml-org/llama.cpp/releases/download/b8683/llama-b8683-bin-win-cuda-12.4-x64.zip",
                  "9e594d41e90eb72cd01915d9031fad9842029e1786eed33dbcc9d9091780afea"),
    NativeArchive("llama-b8683-bin-win-vulkan-x64.zip",
                  "https://github.com/ggml-org/llama.cpp/releases/download/b8683/llama-b8683-bin-win-vulkan-x64.zip",
                  "d337941196b5b03227fc151da3b181eb27c2d6ee571803fd8abc9583aeb6356a"),
)
OPENMP_ARCHIVE = NativeArchive(
    "llvm-openmp-15.0.5-h91493d7_0.tar.bz2",
    "https://api.anaconda.org/download/conda-forge/llvm-openmp/15.0.5/win-64/llvm-openmp-15.0.5-h91493d7_0.tar.bz2",
    "b37927ab18ae051745d0cbc9503ea76153b2681dadea3ce6076c909ea879ab1e",
)
# 官方 Windows 归档内的微软 OpenMP 文件不属于可再分发清单，因此使用公开 LLVM 构建替换。
OPENMP_MEMBER = "Library/bin/libomp.dll"
OPENMP_DLL = "libomp140.x86_64.dll"
NATIVE_DLL_SHA256 = {
    "ggml-base.dll": "301f8143737e903e8bfb14c4be62b62a8381be1074132a40438b13072c475d74",
    "ggml-cpu-alderlake.dll": "c2abf093940c8ad54f9c0e632806e2ff6d72700c9105f57c324d31ad7b1cc938",
    "ggml-cpu-cannonlake.dll": "3f7a3ce226f5827d8b4774fe9a9485499e932ae74a9266466fc6c32b926aa3b1",
    "ggml-cpu-cascadelake.dll": "ac6688d2befde8037fe2cdd461171153b85c9022ed9c41d48677f538aaaf6d5d",
    "ggml-cpu-cooperlake.dll": "01c288ed18fed564fe6268d348a5a5483fedcb98290a68076fede37ea74f3dde",
    "ggml-cpu-haswell.dll": "f682c0b0672db2929e2cdf83bc954fbe897842d9a737ebbfc4135b0ae4031ea8",
    "ggml-cpu-icelake.dll": "11353cdab8a7dedbec968519adcd9d2c504a9a911beaecec5f0212da97bf40df",
    "ggml-cpu-ivybridge.dll": "adb65391c7c50f093ee36c785adfeab38b05132c5d7f86fa0f0f2e8ddb47436e",
    "ggml-cpu-piledriver.dll": "9c2ace2431c7d0a84d09deb7681cf2ad4fe5ace1cb583cb967b4de5467feb145",
    "ggml-cpu-sandybridge.dll": "7d7bc8cb0a222df061bf4b08be6aa680f29c27f2632296d10b3b8ed8472f044d",
    "ggml-cpu-sapphirerapids.dll": "4139be8692249e16ecf87001370775bd82a80cb723f40294b07e9680d96f2f2a",
    "ggml-cpu-skylakex.dll": "21a424bc5222615dd9490b3d306fc19623f7ef78610b4032af8962e3cef238fa",
    "ggml-cpu-sse42.dll": "6798bc005cfcfe13d7a5f2e96627f99779cd3d1d28222d1a3acbe76a242c90da",
    "ggml-cpu-x64.dll": "fa309588ce99bea28b5d687ad51a6489a7501ff858fa58b175020e3af0e6af1f",
    "ggml-cpu-zen4.dll": "bb03ad39d0c70a10d8d2ce7270360cbfd6983b50794b2b10b37d6a373d50a583",
    "ggml-cuda.dll": "29e7bf4dc559fa2e3cdcf853ef9fdf558d1e53eef692e76cf2008351dd8a8474",
    "ggml-rpc.dll": "77023feca15da6c475f4987eab26395a5bc079ba5b98b8f2a9ed5a148cb59837",
    "ggml-vulkan.dll": "c59df39c9a07f279fc6aab39c4f9181baee53266020295f0f07a7a145e6d5763",
    "ggml.dll": "dc579f62164e87df6f804be159348b5b0e4f199f746acc0791cb5c63910a669c",
    OPENMP_DLL: "89faf9654bdcbc72af33ef5a2d02268215f2f53ec2da183041996e1ac0c2c9f0",
    "llama.dll": "10c5b7e7d44a19daf6aff56fb7f3b83ecdee8078b058b0604050e77d002e4476",
    "mtmd.dll": "8ec940f47efdb16d4c50812acc7ab3acce5a96d4b36b3f2aac9e523a8bbf6beb",
}


@dataclass(frozen=True, slots=True)
class OptionalNativeAsset:
    """描述可选 Phase 2 纯 C-ABI 原生加速库的平台元数据。

    Args:
        platform: 平台标识（``windows``、``linux``、``darwin``）。
        filename: 动态库文件名。
        abi_version: 期望匹配的 C-ABI 版本号。
        manifest_filename: CI 构建附带的可选摘要清单文件名。
    """

    platform: str
    filename: str
    abi_version: int = 1
    manifest_filename: str = "streamvox-core-manifest.json"


STREAMVOX_CORE_LIB_ENV = "STREAMVOX_CORE_LIB"
# streamvox_core 为可选纯 C-ABI 原生加速层，绝不纳入必选 NATIVE_DLL_SHA256 发行清单。
OPTIONAL_NATIVE_CORE_ASSETS: dict[str, OptionalNativeAsset] = {
    "windows": OptionalNativeAsset("windows", "streamvox_core.dll", abi_version=1),
    "linux": OptionalNativeAsset("linux", "libstreamvox_core.so", abi_version=1),
    "darwin": OptionalNativeAsset("darwin", "libstreamvox_core.dylib", abi_version=1),
}
# 允许在 streamvox/bin/ 中与三后端发行库旁路共存的可选 streamvox_core 文件名（含各平台库与独立清单）。
OPTIONAL_NATIVE_CORE_FILENAMES: frozenset[str] = frozenset(
    {
        name
        for asset in OPTIONAL_NATIVE_CORE_ASSETS.values()
        for name in (asset.filename, asset.manifest_filename)
    }
)


def streamvox_core_filename() -> str:
    """返回当前平台对应的可选 ``streamvox_core`` 动态库文件名。

    Returns:
        平台动态库文件名（Windows 为 ``streamvox_core.dll``，Linux 为 ``libstreamvox_core.so``）。
    """
    if os.name == "nt":
        return OPTIONAL_NATIVE_CORE_ASSETS["windows"].filename
    if sys.platform == "darwin":
        return OPTIONAL_NATIVE_CORE_ASSETS["darwin"].filename
    return OPTIONAL_NATIVE_CORE_ASSETS["linux"].filename


def _resolve_core_candidate(candidate: str | Path, filename: str) -> Path | None:
    """将文件路径或目录路径规整为存在的动态库绝对路径；路径非法或不存在时返回 None。"""
    text = str(candidate).strip()
    if not text:
        return None
    try:
        path = Path(text).expanduser()
        if path.is_dir():
            path = path / filename
        if not path.is_file():
            return None
        return path.resolve()
    except (OSError, ValueError):
        return None


def find_streamvox_core_library(
    *,
    explicit_path: str | Path | None = None,
    bin_dir: str | Path | None = None,
) -> Path | None:
    """按固定优先级探测可选 ``streamvox_core`` 动态库，未安装或路径非法时安全返回 None。

    探测优先级：``explicit_path`` → ``STREAMVOX_CORE_LIB`` 环境变量 →
    ``bin_dir``（缺省为 ``streamvox/bin``）下的平台动态库。

    Args:
        explicit_path: 显式指定的动态库文件或目录路径；传入时仅解析该路径。
        bin_dir: 可选默认搜索目录，缺省为 ``streamvox/bin``。

    Returns:
        命中存在的动态库绝对路径；缺失或路径非法时返回 None。
    """
    filename = streamvox_core_filename()
    if explicit_path is not None:
        return _resolve_core_candidate(explicit_path, filename)

    env_path = os.getenv(STREAMVOX_CORE_LIB_ENV)
    if env_path:
        resolved_env = _resolve_core_candidate(env_path, filename)
        if resolved_env is not None:
            return resolved_env

    default_dir = Path(__file__).resolve().parent / "bin" if bin_dir is None else Path(bin_dir)
    return _resolve_core_candidate(default_dir / filename, filename)


def sha256_file(path: Path) -> str:
    """分块计算原生文件或下载归档的摘要。

    Args:
        path: 待校验的文件。
    Returns:
        十六进制摘要。
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def native_manifest() -> dict:
    """返回原生库、公开归档及 OpenMP 替换来源的固定清单。

    Returns:
        可以直接写入发行包的来源材料。
    """
    return {"llama_tag": LLAMA_TAG, "llama_commit": LLAMA_COMMIT,
            "archives": [asdict(archive) for archive in LLAMA_ARCHIVES],
            "openmp_override": {**asdict(OPENMP_ARCHIVE), "member": OPENMP_MEMBER,
                                "destination": OPENMP_DLL, "license": "Apache-2.0 WITH LLVM-exception"},
            "dll_sha256": dict(NATIVE_DLL_SHA256)}


def download_archive(archive: NativeArchive, cache_dir: Path) -> Path:
    """缓存固定归档，拒绝使用损坏缓存或下载不匹配内容。

    Args:
        archive: 包含固定地址和摘要的资产。
        cache_dir: 可复用的下载缓存目录。
    Returns:
        已完成摘要校验的归档路径。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / archive.filename
    if destination.exists():
        if sha256_file(destination) != archive.sha256:
            raise ValueError(f"原生资产缓存摘要不匹配：{destination}")
        return destination
    request = Request(archive.url, headers={"User-Agent": "StreamVox-native-assets/2"})
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=cache_dir, suffix=".download", delete=False) as handle:
            temporary_path = Path(handle.name)
            with urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
        if sha256_file(temporary_path) != archive.sha256:
            raise ValueError(f"下载的原生归档摘要不匹配：{archive.filename}")
        temporary_path.rename(destination)
        return destination
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def merge_native_archives(archive_paths: list[Path], openmp_path: Path, destination: Path) -> None:
    """只提取已批准 DLL，同名内容一致才合并，并单独替换 OpenMP。

    Args:
        archive_paths: 已校验的 llama.cpp 归档。
        openmp_path: 已校验的公开 LLVM OpenMP 归档。
        destination: 新建的原生库暂存目录。
    Returns:
        无返回值；出现冲突、缺库或摘要异常立即失败。
    """
    destination.mkdir(parents=True, exist_ok=True)
    for archive_path in archive_paths:
        with ZipFile(archive_path) as archive:
            for member in archive.infolist():
                name = PurePosixPath(member.filename).name
                if name not in NATIVE_DLL_SHA256 or name == OPENMP_DLL:
                    continue
                with archive.open(member) as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                target = destination / name
                # 重名库必须逐字节对应同一版本，禁止后写入的后端静默覆盖公共依赖。
                if target.exists() and sha256_file(target) != digest:
                    raise ValueError(f"原生归档存在同名 DLL 冲突：{name}")
                if digest != NATIVE_DLL_SHA256[name]:
                    raise ValueError(f"原生 DLL 摘要不匹配：{name}")
                if target.exists():
                    continue
                with archive.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
    # 不使用归档自带的微软 OpenMP；只读取公开 LLVM 包中的固定普通文件，禁止通用路径解压。
    with tarfile.open(openmp_path, "r:bz2") as archive:
        member = archive.getmember(OPENMP_MEMBER)
        if not member.isfile():
            raise ValueError("LLVM OpenMP 资产必须是普通 DLL 文件。")
        with archive.extractfile(member) as source, (destination / OPENMP_DLL).open("xb") as output:
            shutil.copyfileobj(source, output)
    validate_native_directory(destination, require_manifest=False)
    (destination / "native-manifest.json").write_text(
        json.dumps(native_manifest(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def validate_native_directory(directory: Path, *, require_manifest: bool = True) -> None:
    """核对完整三后端 DLL 清单与公开来源材料，同时放行旁路共存的可选 ``streamvox_core`` 资产。

    Args:
        directory: 待打包或运行期使用的原生库目录。
        require_manifest: 是否要求来源清单已经写入。
    Returns:
        无返回值；缺库、存在未批准未知文件或内容异常立即失败。
    """
    expected = set(NATIVE_DLL_SHA256)
    if require_manifest:
        expected.add("native-manifest.json")
    if not directory.is_dir():
        raise ValueError("原生库目录必须精确包含已批准的三后端 DLL 与来源清单。")
    actual = {path.name for path in directory.iterdir()}
    # 仅允许已批准三后端资产及独立可选 streamvox_core 文件共存，其余未知文件一律阻断。
    optional_present = actual - expected
    if not expected.issubset(actual) or (optional_present - OPTIONAL_NATIVE_CORE_FILENAMES):
        raise ValueError("原生库目录必须精确包含已批准的三后端 DLL 与来源清单。")
    for optional_name in optional_present:
        if not (directory / optional_name).is_file():
            raise ValueError(f"可选原生核心资产必须为普通文件：{optional_name}")
    for name, digest in NATIVE_DLL_SHA256.items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"原生 DLL 摘要不匹配：{name}")
    if require_manifest:
        actual_manifest = json.loads((directory / "native-manifest.json").read_text(encoding="utf-8"))
        if actual_manifest != native_manifest():
            raise ValueError("原生库来源清单与当前固定资产不一致。")


def prepare_native_assets(cache_dir: Path, destination: Path) -> Path:
    """在独立暂存目录完成合并与审计后装配原生库。

    Args:
        cache_dir: 固定归档下载缓存。
        destination: 项目或发行暂存目录中的原生库目录。
    Returns:
        已完成准备的原生库目录。
    """
    archives = [download_archive(archive, cache_dir) for archive in LLAMA_ARCHIVES]
    openmp = download_archive(OPENMP_ARCHIVE, cache_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".native-", dir=destination.parent) as work:
        merged = Path(work) / "bin"
        merge_native_archives(archives, openmp, merged)
        if destination.exists():
            allowed = set(NATIVE_DLL_SHA256) | {"native-manifest.json"} | OPTIONAL_NATIVE_CORE_FILENAMES
            unknown = {path.name for path in destination.iterdir()} - allowed
            if unknown:
                raise ValueError(f"原生库目标目录含未知文件：{sorted(unknown)}")
            # 只替换明确批准的发行文件，保留目录本身与可选 streamvox_core 资产，避免递归清理用户工作区。
            for source in merged.iterdir():
                source.replace(destination / source.name)
        else:
            merged.rename(destination)
    validate_native_directory(destination)
    return destination


# 官方 macOS 发布包中只有 Apple Silicon 版本包含 Metal。
_MACOS_BUILD = {
    "arm64": ("arm64", "c00f88a97d289338e98d4ccf16ffeccd9aeb95afd7da84d1f79c96a7ccdfbbcb"),
    "x86_64": ("x64", "95dc05176274b87ffb94b7214b8cd9b1326295a34bbc96e5e9d37dcfedb11f46"),
}


def macos_archive(arch: str) -> NativeArchive:
    """按宿主机架构选用与 Python 绑定版本相同的 b8683 归档。"""
    if arch not in _MACOS_BUILD:
        raise ValueError(f"不支持的 macOS 架构 {arch!r}")
    platform_id, digest = _MACOS_BUILD[arch]
    name = f"llama-{LLAMA_TAG}-bin-macos-{platform_id}.tar.gz"
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{name}"
    return NativeArchive(name, url, digest)


def macos_library_names(arch: str) -> tuple[str, ...]:
    macos_archive(arch)
    names = ("llama", "ggml", "ggml-base", "ggml-blas", "ggml-cpu", "ggml-rpc")
    if arch == "arm64":
        names += ("ggml-metal",)
    return tuple(f"lib{name}.dylib" for name in names)


def macos_native_manifest(arch: str, hashes: dict[str, str]) -> dict:
    return {
        "llama_tag": LLAMA_TAG,
        "llama_commit": LLAMA_COMMIT,
        "arch": arch,
        "archive": asdict(macos_archive(arch)),
        "files": hashes,
    }


def validate_macos_directory(directory: Path, arch: str) -> None:
    """检查发布目录，只允许目标架构的 llama.cpp 依赖和来源清单。"""
    names = macos_library_names(arch)
    expected = {*names, "native-manifest.json"}
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != expected:
        raise ValueError("macOS 动态库清单不全或混入其他平台文件")
    if any(p.is_symlink() or not p.is_file() for p in directory.iterdir()):
        raise ValueError("macOS 发行目录只能包含普通文件")
    manifest = json.loads((directory / "native-manifest.json").read_text(encoding="utf-8"))
    actual = {name: sha256_file(directory / name) for name in names}
    for name, digest in actual.items():
        if manifest.get("files", {}).get(name) != digest:
            raise ValueError(f"macOS 动态库摘要不匹配：{name}")
    if manifest != macos_native_manifest(arch, actual):
        raise ValueError("macOS 原生资产来源或架构不匹配")


def prepare_macos_assets(cache_dir: Path, destination: Path, arch: str) -> Path:
    """从已校验归档提取动态库，改写相对加载路径，逐件签名，再安装到目标目录。"""
    if sys.platform != "darwin":
        raise RuntimeError("请在目标 Mac 上准备动态库")
    names = macos_library_names(arch)
    if destination.is_symlink():
        raise ValueError("不能将动态库写入符号链接")
    if destination.exists():
        unknown = {p.name for p in destination.iterdir()} - set(names) - {"native-manifest.json"}
        if unknown:
            raise ValueError(f"原生库目标目录含未知文件：{sorted(unknown)}")
    archive = download_archive(macos_archive(arch), cache_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".macos-", dir=destination.parent) as tmp:
        staging = Path(tmp) / "bin"
        staging.mkdir()
        hashes = {}
        with tarfile.open(archive) as bundle:
            # wheel 不保留原始的多级符号链接。只取每个获准名称对应的唯一普通文件。
            files = [m for m in bundle if m.isfile() and m.name.endswith(".dylib")]
            for name in names:
                stem = name.removesuffix(".dylib")
                matches = [m for m in files if PurePosixPath(m.name).name.partition(".")[0] == stem]
                if len(matches) != 1:
                    raise ValueError(f"macOS 归档缺少或重复包含 {name}")
                target = staging / name
                with bundle.extractfile(matches[0]) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                target.chmod(0o755)
                subprocess.run(["/usr/bin/lipo", target, "-verify_arch", arch], check=True)
                cmd = ["/usr/bin/install_name_tool", "-id", f"@loader_path/{name}"]
                for dep in names:
                    if dep != name:
                        cmd.extend(["-change", f"@rpath/{dep[:-6]}.0.dylib", f"@loader_path/{dep}"])
                subprocess.run([*cmd, target], check=True)
                subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", target], check=True)
                hashes[name] = sha256_file(target)
        (staging / "native-manifest.json").write_text(
            json.dumps(macos_native_manifest(arch, hashes), indent=2) + "\n", encoding="utf-8"
        )
        validate_macos_directory(staging, arch)
        if destination.exists():
            for file in staging.iterdir():
                file.replace(destination / file.name)
        else:
            staging.rename(destination)
    validate_macos_directory(destination, arch)
    return destination


def main() -> None:
    """准备公开来源的 Windows 三后端 DLL。"""
    parser = argparse.ArgumentParser(description="准备固定公开来源的 StreamVox 原生库。")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    cache_dir = args.cache_dir or project_root / ".artifacts/native" / LLAMA_TAG
    if not cache_dir.is_absolute():
        cache_dir = project_root / cache_dir
    if sys.platform == "darwin":
        print(prepare_macos_assets(cache_dir, project_root / "streamvox/bin", platform.machine()))
    else:
        print(prepare_native_assets(cache_dir, project_root / "streamvox/bin"))


if __name__ == "__main__":
    main()
