"""ZONOS3-Mini 可选编码器和预设。与主包固定到同一提交，不改变已有音色兼容指纹。"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock, Timeout

from .manifests import DEFAULT_MODELSCOPE_REPOS
from .model_bundle import sha256_file
from .upstream import REVISIONS

MODEL = "zonos3-mini-gguf"
ENCODERS = ("gguf/zac-encoder.gguf", "gguf/ssl-teacher.gguf")
# 只允许这些非可执行文件。名称和官方 id 均可选用。
PRESETS = {
    "Cillian": ["default_2c5123a959875341", "gguf/voices/English/Cillian_en-Irish_M_1"],
    "Imogen": ["default_b78b28baf5c31a1d", "gguf/voices/English/Imogen_en-British_F_1"],
    "Jett": ["default_c95cf57259ed7313", "gguf/voices/English/Jett_en-energetic_M_1"],
    "Morgana": ["default_40a3ba1017bfb68a", "gguf/voices/English/Morgana_en-witch_F_1"],
    "Rupert": ["default_3765f0d1140c05c0", "gguf/voices/English/Rupert_en-British_M_1"],
    "Sakura": ["default_c5e098c322aae901", "gguf/voices/English/Sakura_en-anime_F_1"],
    "Savannah": ["default_de4d191ca7574982", "gguf/voices/English/Savannah_en-American_F_1"],
    "Thaddeus": ["default_3c00e421e684f949", "gguf/voices/English/Thaddeus_en-announcervoice_M_1"],
    "Willow": ["default_940eaff39a929da0", "gguf/voices/English/Willow_en-asrm_F_1"],
    "Wyatt": ["default_34370fd91e3484ef", "gguf/voices/English/Wyatt_en-American_M_1"],
    "Gaspard": ["default_517319c805b927e9", "gguf/voices/French/Gaspard_fr_M_1"],
    "Liesel": ["default_09d206a5b067ae71", "gguf/voices/German/Liesel_de_F_1"],
    "Wolfgang": ["default_ec650ef042ed1f14", "gguf/voices/German/Wolfgang_de_M_1"],
    "Ananya": ["default_f76cf78a50cf8496", "gguf/voices/Hindi/Ananya_hi_F_1"],
    "Arjun": ["default_849a62ace1f85759", "gguf/voices/Hindi/Arjun_hi_M_1"],
    "Ginevra": ["default_792987ff6236e50d", "gguf/voices/Italian/Ginevra_it_F_1"],
    "Lorenzo": ["default_ccb71e6596453e72", "gguf/voices/Italian/Lorenzo_it_M_1"],
    "Minjun": ["default_aa6e36b246dc01f9", "gguf/voices/Korean/Minjun_ko_M_1"],
    "Seoyeon": ["default_b7a257a5b1478493", "gguf/voices/Korean/Seoyeon_ko_F_1"],
    "Haoran": ["default_d8a9b688b64e638d", "gguf/voices/Mandarin Chinese/Haoran_zh-energetic_M_1"],
    "Meilin": ["default_eaee7325255d4783", "gguf/voices/Mandarin Chinese/Meilin_zh-energetic_F_1"],
    "Leonor": ["default_e11f53895cad62fa", "gguf/voices/Portuguese/Leonor_pt_F_1"],
    "Thiago": ["default_4562e98e005b69cc", "gguf/voices/Portuguese/Thiago_pt_M_1"],
    "Rodrigo": ["default_87250baa043e5bba", "gguf/voices/Spanish/Rodrigo_es_M_1"],
    "Ximena": ["default_43e790fc116fd62a", "gguf/voices/Spanish/Ximena_es_F_1"],
    "Chaitanya": ["default_26fb443b7759bce0", "gguf/voices/Telugu/Chaitanya_te_M_1"],
    "Sravya": ["default_c3bb44b62cf13a5c", "gguf/voices/Telugu/Sravya_te_F_1"],
}
FILES = {
    "gguf/ssl-teacher.gguf": [
        1548700000,
        "59e4f150e1ccdf54e6349b06605c2274f2262139678688025b6614f1393e415a",
    ],
    "gguf/voices/English/Cillian_en-Irish_M_1.codes.npy": [
        5928,
        "dadae1124c63cda7a0627fd282d54aa255a8800155eae1b9da54b08b345c2f10",
    ],
    "gguf/voices/English/Cillian_en-Irish_M_1.embedding.npy": [
        896,
        "f3125fae2f679fb5c8128d308ddd02986fd7d914975d17cc6dadf9eb130b1061",
    ],
    "gguf/voices/English/Imogen_en-British_F_1.codes.npy": [
        7728,
        "c906f6c405c9078607fe9c54cf1b71ef0e112839490499e34bf8791ed1ad7e86",
    ],
    "gguf/voices/English/Imogen_en-British_F_1.embedding.npy": [
        896,
        "683424b91faeade48c8a92e05e1c3679366abbba443ef62eccba8dc40de48e9e",
    ],
    "gguf/voices/English/Jett_en-energetic_M_1.codes.npy": [
        6608,
        "8f32e946509673ae422c37cc9b79957cb569f212360745f9110d343f6f1f9f2c",
    ],
    "gguf/voices/English/Jett_en-energetic_M_1.embedding.npy": [
        896,
        "624b749d220dac7fdcda479b1964cb8f7de58c838c1357f2f0161dac06e34f48",
    ],
    "gguf/voices/English/Morgana_en-witch_F_1.codes.npy": [
        12448,
        "2f60227a9f7cdc6ce696548f4c28c199d3f5afeadf7317a1bde132575a1ed731",
    ],
    "gguf/voices/English/Morgana_en-witch_F_1.embedding.npy": [
        896,
        "a817387697c43138639aa1e52a9e42d9f3a629655e0faea5ac8565eb8e57c091",
    ],
    "gguf/voices/English/Rupert_en-British_M_1.codes.npy": [
        8048,
        "abf42171c7402fea5888ec350a50b64fd78777e44d7caf665c04e4e2b629fc79",
    ],
    "gguf/voices/English/Rupert_en-British_M_1.embedding.npy": [
        896,
        "0c68e699376dbafdc1ab0fadc133f48e7df9cb33b3a7b80b05f42c5c0aad8fa7",
    ],
    "gguf/voices/English/Sakura_en-anime_F_1.codes.npy": [
        9168,
        "4b8c8288b45e1a3ff5aa3adc05a4af386f5889e9ab47902ff36f9daa8900ded2",
    ],
    "gguf/voices/English/Sakura_en-anime_F_1.embedding.npy": [
        896,
        "daf3e82d2e6f2ce2fe90c73473a312a721295ae7f85763f99c87ee2f861063a9",
    ],
    "gguf/voices/English/Savannah_en-American_F_1.codes.npy": [
        6968,
        "f6e450fea8fa521c6be32b64fc61f48d6f9fd8301fe5759abd2315ce6ac946fb",
    ],
    "gguf/voices/English/Savannah_en-American_F_1.embedding.npy": [
        896,
        "dd81587e66f96fb62da47ef13d5d867de464ca386a83f01b4403cdd19629ca6c",
    ],
    "gguf/voices/English/Thaddeus_en-announcervoice_M_1.codes.npy": [
        9368,
        "5c76de5bf16fd10282fced313c6c00a03fa2150b1df4c2382e19c6cbad65f179",
    ],
    "gguf/voices/English/Thaddeus_en-announcervoice_M_1.embedding.npy": [
        896,
        "fc8e21356730988aa20da70123991404345e0bdbfe3afe31e6371d8d93095461",
    ],
    "gguf/voices/English/Willow_en-asrm_F_1.codes.npy": [
        15048,
        "29ca4c14c16bb09b2bc48bb93f2d5a56327558d64271e54ebd1f713a4204905b",
    ],
    "gguf/voices/English/Willow_en-asrm_F_1.embedding.npy": [
        896,
        "6ebb84309f21f1dcbe6371e2355dc98f8ee3d0aee5850c305d06a73fe0a7c222",
    ],
    "gguf/voices/English/Wyatt_en-American_M_1.codes.npy": [
        10248,
        "7a854f9b66eefa9203a9f752c2a1ec808345b4d72ac34f8547ee776c58e4b72f",
    ],
    "gguf/voices/English/Wyatt_en-American_M_1.embedding.npy": [
        896,
        "b39d377b653ebaca6bbd4ecd13c382fe16d81f0cfae27217d9b626e5589a0511",
    ],
    "gguf/voices/French/Gaspard_fr_M_1.codes.npy": [
        11488,
        "34293ea302d3a47c17ab2f8514fb3a3354dc4ad695581d9b2f93fb37476ee1f7",
    ],
    "gguf/voices/French/Gaspard_fr_M_1.embedding.npy": [
        896,
        "6e19a9a545af6a263c00b997368d8396ff8abc761b53dce2a6d4df735f0766e9",
    ],
    "gguf/voices/German/Liesel_de_F_1.codes.npy": [
        6928,
        "6952aa3383e1181610b3b88115ff2fa20a2a2da0686c9b19f2cf0f57f96ab92e",
    ],
    "gguf/voices/German/Liesel_de_F_1.embedding.npy": [
        896,
        "2d44e40f8c1f43fcabaabf301e14bfc48325bf4596cb04e076d662d8b2724c5d",
    ],
    "gguf/voices/German/Wolfgang_de_M_1.codes.npy": [
        7488,
        "553a4dd74cc650ea333c49033f5b459e1faa7244cfa4185862cce1a223fe41e1",
    ],
    "gguf/voices/German/Wolfgang_de_M_1.embedding.npy": [
        896,
        "3a0e305b2789f79b843d96628b275b5d8f3f877f89c80e87fe57bf6078901467",
    ],
    "gguf/voices/Hindi/Ananya_hi_F_1.codes.npy": [
        7768,
        "85288fd646bb836b2424faad617d13f311c4ce129a48d7f9577bbfe29df9aa5b",
    ],
    "gguf/voices/Hindi/Ananya_hi_F_1.embedding.npy": [
        896,
        "f7acf756273d86131de701d51b25a7e0b3323d724b7e98a0c890fcf176f85a14",
    ],
    "gguf/voices/Hindi/Arjun_hi_M_1.codes.npy": [
        7128,
        "dec52799002595008cf710381b5eb5f2acf0edd82fb28636c1bbef4aba9df618",
    ],
    "gguf/voices/Hindi/Arjun_hi_M_1.embedding.npy": [
        896,
        "9cb0eb4cc81b79acadedb173e1fbbc0203bf71ea9ae66e56bd76393386f25815",
    ],
    "gguf/voices/Italian/Ginevra_it_F_1.codes.npy": [
        6808,
        "91e5f1a6ccc71d55840e4277a4f00c900e01e446e956949a5651c2e5657f2d4f",
    ],
    "gguf/voices/Italian/Ginevra_it_F_1.embedding.npy": [
        896,
        "950ecf44f57fd053effd83c65f7f35059df0dcd1bb99dbc197b6649507171621",
    ],
    "gguf/voices/Italian/Lorenzo_it_M_1.codes.npy": [
        7488,
        "e25cc35719d796ba7ace4a0ec563d159cfe31e978f78098b126b2a8c7f3fbc02",
    ],
    "gguf/voices/Italian/Lorenzo_it_M_1.embedding.npy": [
        896,
        "a355bb33b907130985b74eae3fa05e4aa19d7fe7233f26c0416afad0726c2367",
    ],
    "gguf/voices/Korean/Minjun_ko_M_1.codes.npy": [
        7288,
        "2b40a0d108b5188be2fb8695eb0f28b5a6f16c4dd485fba4ab82876b46e79522",
    ],
    "gguf/voices/Korean/Minjun_ko_M_1.embedding.npy": [
        896,
        "ab3d9c60c3f36080fd7e9eebd20c8ece42059236dd83f19980e5e4dbca94fc4e",
    ],
    "gguf/voices/Korean/Seoyeon_ko_F_1.codes.npy": [
        7048,
        "d6ca0cb788e610d56b02824108aa7c54e115bdab1eaeca81330b1475f6de9d15",
    ],
    "gguf/voices/Korean/Seoyeon_ko_F_1.embedding.npy": [
        896,
        "dddb6aa68c3febe83ca656c959f4d78246c72e011cde72c3745d1a46a37d8345",
    ],
    "gguf/voices/Mandarin Chinese/Haoran_zh-energetic_M_1.codes.npy": [
        6608,
        "033e6e1acb03cacf2dc9278f752c43774224747e3aa91882113422ab35dbfbb6",
    ],
    "gguf/voices/Mandarin Chinese/Haoran_zh-energetic_M_1.embedding.npy": [
        896,
        "b056f91bcbf4ffda432459f8c6a80b37cdc98cd82fd296e29cf2584325809c6c",
    ],
    "gguf/voices/Mandarin Chinese/Meilin_zh-energetic_F_1.codes.npy": [
        6888,
        "8a3b3aef695ca75788eea98d94d8580d2147c783f427e08cf4ed2d66ecf5c4c6",
    ],
    "gguf/voices/Mandarin Chinese/Meilin_zh-energetic_F_1.embedding.npy": [
        896,
        "8430a2852291d874f327666d05bd15ee854a009cc54b9d3cdba9005d6bc7f59b",
    ],
    "gguf/voices/Portuguese/Leonor_pt_F_1.codes.npy": [
        7448,
        "56f4c8d2d6f856305e250966710fa7669244ef1d86ffd82659ade969755c7f88",
    ],
    "gguf/voices/Portuguese/Leonor_pt_F_1.embedding.npy": [
        896,
        "c4074805d713ac20444253f1b98f814b7f27c43b6ab29bb2f0feeaaae8f7e4b2",
    ],
    "gguf/voices/Portuguese/Thiago_pt_M_1.codes.npy": [
        8848,
        "b63efbc88127b88ad89740eed377a0f1600c4e2ae0deb030e574f8b7b9c6c667",
    ],
    "gguf/voices/Portuguese/Thiago_pt_M_1.embedding.npy": [
        896,
        "fd1eee487091ef60636fe08cbafc15133c34a3f697629e1057e749c5b9893dc0",
    ],
    "gguf/voices/Spanish/Rodrigo_es_M_1.codes.npy": [
        6408,
        "1d6ff61ab49a2f3cfeb116afa80adcc33290cd5c7d7cb4c50181f4359c52b1c0",
    ],
    "gguf/voices/Spanish/Rodrigo_es_M_1.embedding.npy": [
        896,
        "0305b7ab40d5d4a1df07ed7aa1c164f64ede1ac4b6250fa56383b4c3ae03e1e1",
    ],
    "gguf/voices/Spanish/Ximena_es_F_1.codes.npy": [
        7968,
        "b571c52d7543867bb2299e0626cea9d6f6c6c9a3bffabc85570baf08897dafb9",
    ],
    "gguf/voices/Spanish/Ximena_es_F_1.embedding.npy": [
        896,
        "b9cc1284c52003705619b37f2c25c59e170d2c70650af39e5692b2fe91782bd6",
    ],
    "gguf/voices/Telugu/Chaitanya_te_M_1.codes.npy": [
        6368,
        "7003a4812a759171470f3187955e1b5c27f37bd449eb4bc012d7ac8620d0e9f7",
    ],
    "gguf/voices/Telugu/Chaitanya_te_M_1.embedding.npy": [
        896,
        "ca818012cf5656d12eb3bccdfad4086831a6a892f8e7bf2277ca11bf921e5eb7",
    ],
    "gguf/voices/Telugu/Sravya_te_F_1.codes.npy": [
        6928,
        "e938016bb413c48bb5deb0bf80515f646bd5b7374f5bfb4d616a8ba3e254f373",
    ],
    "gguf/voices/Telugu/Sravya_te_F_1.embedding.npy": [
        896,
        "a62e330ccfe900dbc4caac3e57d661adf284da8c967072dbe91bab154df79c0f",
    ],
    "gguf/zac-encoder.gguf": [
        4034646368,
        "4c4335196486fd24cc56b24a40ac4548f8cc58a6400bce8e4af4e72160b18053",
    ],
}


def preset_file(name, mode):
    if mode not in ("embedding", "reference"):
        raise ValueError("不支持的预设 speaker_mode")
    if isinstance(name, str):
        for label, (uid, stem) in PRESETS.items():
            if name.casefold() in (label.casefold(), uid):
                return stem + (".codes.npy" if mode == "reference" else ".embedding.npy")
    raise ValueError(f"未知 ZONOS3 preset {name!r}，可选 {', '.join(PRESETS)}")


def _safe(root, name):
    path = root / name
    if root.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"可选资产路径越界 {name}")
    return path


def _valid(path, size, digest):
    return path.is_file() and path.stat().st_size == size and sha256_file(path) == digest


def _copy(source, path, asset, check, progress):
    digest = hashlib.sha256()
    written = 0
    if source.stat().st_size != asset["size"]:
        raise ValueError(f"可选资产尺寸校验失败 {path.name}")
    temporary = None
    try:
        with source.open("rb") as src, NamedTemporaryFile(dir=path.parent, delete=False) as dst:
            temporary = Path(dst.name)
            while data := src.read(4 * 1024**2):
                check()
                written += dst.write(data)
                digest.update(data)
                progress(written)
        if digest.hexdigest() != asset["sha256"]:
            raise ValueError(f"可选资产摘要校验失败 {path.name}")
        check()
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ensure(
    root, names, *, local_snapshot=None, offline=False, check=lambda: None, report=lambda *args: None
):
    """独立校验按需文件。显式离线或传入本地快照时绝不访问网络。"""
    from .pinned_download import _fetch, _parallel

    root = Path(root)
    names = list(dict.fromkeys(names))
    if not all(isinstance(name, str) and name in FILES for name in names):
        raise ValueError("未登记的 ZONOS3 可选资产")
    paths = [_safe(root, name) for name in names]
    endpoint = f"https://modelscope.cn/api/v1/models/{DEFAULT_MODELSCOPE_REPOS[MODEL]}/repo"

    def get_file(session, asset, check, progress):
        name = asset["path"]
        target = _safe(root, name)
        check()
        if _valid(target, asset["size"], asset["sha256"]):
            return
        if local_snapshot is not None:
            source = Path(local_snapshot).expanduser()
            if (source / "ckpt").is_dir():
                source = source / "ckpt"
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy(_safe(source, name), target, asset, check, progress)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            _fetch(session, endpoint, REVISIONS[MODEL], asset, target, check, progress)

    assets = [{"path": n, "size": FILES[n][0], "sha256": FILES[n][1]} for n in names]
    # 已备好的只读目录不写锁文件。相同下载任务通过跨进程锁共享 .part。
    for path, asset in zip(paths, assets, strict=True):
        check()
        if not _valid(path, asset["size"], asset["sha256"]):
            if offline and local_snapshot is None:
                if path.is_file():
                    raise ValueError(f"可选资产校验失败 {path.name}")
                raise FileNotFoundError(f"缺少 {path.name}，请先下载 ZONOS3 对应的可选资产")
            break
    else:
        return paths

    root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(_safe(root, ".optional.lock"))
    while True:
        check()
        try:
            lock.acquire(timeout=0.25)
            break
        except Timeout:
            continue
    try:
        _parallel(assets, get_file, check, report)
    finally:
        lock.release()
    return paths
