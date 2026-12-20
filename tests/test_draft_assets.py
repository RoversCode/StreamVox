"""校验手动上传任务只补齐同一份草稿中缺少的发行物。"""

from hashlib import sha256

import pytest

from tools.attach_windows_release import missing_files


@pytest.fixture
def scenario(tmp_path):
    sha = "e" * 40
    names = ("streamvox-3.0.0-cp312-none-win_amd64.whl", "streamvox-3.0.0.tar.gz")
    entries = []
    for name in names:
        (tmp_path / name).write_bytes(b"payload")
        entries.append({"path": name, "size": 7, "sha256": sha256(b"payload").hexdigest()})
    release = {"draft": True, "tag_name": "v3.0.0", "target_commitish": sha, "assets": []}
    return tmp_path, sha, release, {"source_commit": sha, "version": "3.0.0", "artifacts": entries}


def test_partial_upload_preserves_complete_asset(scenario):
    directory, _, release, manifest = scenario
    first, second = manifest["artifacts"]
    release["assets"].append({"name": first["path"], "size": 7, "state": "uploaded",
                              "digest": "sha256:" + first["sha256"]})
    assert missing_files(*scenario) == [directory / second["path"]]


@pytest.mark.parametrize("cause", ["published", "commit", "version", "tampered", "existing", "path"])
def test_refuse_mismatch(scenario, cause):
    directory, _, release, manifest = scenario
    first = manifest["artifacts"][0]
    if cause == "published":
        release["draft"] = False
    elif cause == "commit":
        manifest["source_commit"] = "f" * 40
    elif cause == "version":
        release["tag_name"] = "v3.0.1"
    elif cause == "tampered":
        (directory / first["path"]).write_bytes(b"changed")
    elif cause == "existing":
        release["assets"].append({"name": first["path"], "size": 7, "state": "uploaded", "digest": "sha256:bad"})
    elif cause == "path":
        first["path"] = "../illegal.whl"
    with pytest.raises(ValueError):
        missing_files(*scenario)
