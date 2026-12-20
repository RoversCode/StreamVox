"""验证原生权重只保存张量和有限的布局描述，并拒绝损坏或错配的分片。"""

import json
import platform
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64", reason="需要 Apple Silicon"
)


def _sample(path):
    import mlx.core as mx
    from streamvox.backends.apple.checkpoint import save_component

    x = mx.arange(256).reshape(8, 32).astype(mx.float16)
    state = {"blocks": [(x, None), (x.astype(mx.bfloat16), mx.quantize(x, bits=8, group_size=32))]}
    save_component(path, "example", state, provenance={"precision": "g32"}, shard_bytes=600)
    return state


def test_roundtrip_preserves_tree_dtypes_and_math(tmp_path):
    import mlx.core as mx
    from streamvox.backends.apple.checkpoint import load_component

    path = tmp_path / "example.mlx.json"
    expected = _sample(path)
    assert len(list(tmp_path.glob("*.safetensors"))) >= 2
    actual = load_component(path, "example", {"blocks"})
    assert isinstance(actual["blocks"], list) and isinstance(actual["blocks"][0], tuple)
    assert actual["blocks"][0][1] is None
    assert actual["blocks"][1][0].dtype == mx.bfloat16
    for a, b in zip(actual["blocks"][1][1], expected["blocks"][1][1], strict=True):
        assert a.dtype == b.dtype and mx.array_equal(a, b).item()
    with pytest.raises(ValueError):
        load_component(path, "another-model", {"blocks"})
    with pytest.raises(ValueError):
        load_component(path, "example", {"other"})


@pytest.mark.parametrize("damage", ["path", "component", "format", "truncated", "content"])
def test_wrong_or_tampered_component(tmp_path, damage):
    from streamvox.backends.apple.checkpoint import load_component

    path = tmp_path / "example.mlx.json"
    _sample(path)
    data = json.loads(path.read_text())
    chunk = data["shards"][0]
    shard = tmp_path / chunk["file"]
    if damage == "path":
        chunk["file"] = "../" + chunk["file"]
    elif damage in {"component", "format"}:
        data[damage] = "wrong"
    else:
        contents = shard.read_bytes()
        shard.write_bytes(contents[:-1] if damage == "truncated" else contents[:-1] + bytes([contents[-1] ^ 1]))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_component(path, "example", {"blocks"})


def test_weights_loaded_on_ar_thread_can_be_used_by_vocoder_thread(tmp_path):
    import mlx.core as mx
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from streamvox.backends.apple.checkpoint import load_component

    path = tmp_path / "example.mlx.json"
    from streamvox.backends.apple.checkpoint import save_component

    # Large files are read lazily. Test on the actual vocoder thread boundary.
    save_component(path, "example", {"blocks": mx.arange(2**20).reshape(1024, 1024)}, provenance={})
    with ThreadPoolExecutor(max_workers=1) as ar, ThreadPoolExecutor(max_workers=1) as codec:
        state = ar.submit(load_component, path, "example", {"blocks"}).result()
        result = codec.submit(lambda: np.array(state["blocks"] * 2)).result()
    np.testing.assert_array_equal(result.ravel(), 2 * np.arange(2**20))


def test_streamed_layers_keep_separate_ids_and_check_every_shard(tmp_path):
    import mlx.core as mx
    from streamvox.backends.apple.checkpoint import save_component, load_component

    path = tmp_path / "layers.mlx.json"
    checks = []

    def layers():
        for i in range(12):
            t = mx.full((128, 128), i, dtype=mx.float16)
            yield (t, t)

    save_component(
        path,
        "layers",
        {"layers": layers()},
        provenance={},
        shard_bytes=65536,
        verify=lambda a, b: checks.append(len(b)) or True,
    )
    assert checks == [2] * 6
    state = load_component(path, "layers", {"layers"})
    assert [(a[0, 0].item(), a is b) for a, b in state["layers"]] == [(i, True) for i in range(12)]


def test_single_mmap_per_shard_survives_rename(tmp_path, monkeypatch):
    import numpy as np
    import mlx.core as mx
    from streamvox.backends.apple.checkpoint import mapped_tensors, save_component

    path = tmp_path / "test.mlx.json"
    save_component(
        path,
        "test",
        {"x": mx.arange(32768).reshape(256, 128).astype(mx.float16), "y": mx.arange(1024).astype(mx.bfloat16)},
        provenance={},
    )
    shard = next(tmp_path.glob("*.safetensors"))
    orig = np.memmap
    maps = []

    def capture(*args, **kwargs):
        maps.append(orig(*args, **kwargs))
        return maps[-1]

    monkeypatch.setattr(np, "memmap", capture)
    tensors, _ = mapped_tensors(shard)
    mx.eval(tensors)
    assert len(maps) == 1
    assert np.shares_memory(np.asarray(tensors["t0"]), maps[0])
    assert np.shares_memory(np.asarray(tensors["t1"].view(mx.uint16)), maps[0])
    assert maps[0].mode == "c"
    shard.rename(tmp_path / "retired")
    assert tensors["t0"][2, 8].item() == 264
    assert tensors["t1"][15].item() == 15


@pytest.mark.parametrize("shape", [[-1, 4], [1024**12, 1], [4, 5]])
def test_native_shards_disallow_out_of_bounds_before_mapping(tmp_path, shape):
    from streamvox.backends.apple.checkpoint import mapped_tensors

    body = {"t0": {"dtype": "F32", "shape": shape, "data_offsets": [0, 4]}}
    raw = json.dumps(body).encode()
    p = tmp_path / "bad.safetensors"
    p.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(4))
    with pytest.raises(ValueError):
        mapped_tensors(p)
