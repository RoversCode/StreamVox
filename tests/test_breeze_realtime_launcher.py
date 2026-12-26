"""Exercise only the Mac launcher, with a fake Python command and an isolated terminal."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Mac zsh launcher")


@pytest.mark.parametrize(
    "commands,suffix",
    [
        ("\n", ["--voice", "design1"]),
        ("0\n", []),
        ("x\n3\n", ["--voice", "design3"]),
        ("4\nn\n", ["--voice", "design4"]),
        ("6\ny\n", ["--voice", "design6", "--mandarin"]),
    ],
)
def test_interactive_launcher_uses_only_selected_local_voices(tmp_path, commands, suffix):
    import os
    import pty

    repo = tmp_path / "Mac Demo"
    launcher = repo / "example" / "breeze_realtime.command"
    launcher.parent.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "example" / launcher.name, launcher)
    fake = repo / ".venv" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text('#!/bin/zsh\nprint -rl -- "$@" > "arguments"\n')
    fake.chmod(0o755)
    root = repo / "dist/breeze-realtime-macos/voices"
    for i in range(1, 7):
        voice = root / "breeze-tts-2-gguf" / f"design{i}"
        voice.mkdir(parents=True)
        (voice / "voice_manifest.json").write_text("{}")
    base = ["-m", "streamvox.breeze_realtime", "live"]
    master, terminal = pty.openpty()
    try:
        os.write(master, commands.encode())
        subprocess.run([str(launcher)], cwd=tmp_path, stdin=terminal, timeout=4, check=True)
        seen = (repo / "arguments").read_text().splitlines()
        expected = ["--voice-dir", str(root), *suffix] if suffix else []
        assert seen == base + expected
        subprocess.run([str(launcher), "--seed", "9"], cwd=tmp_path, stdin=terminal, timeout=4, check=True)
        assert (repo / "arguments").read_text().splitlines() == base + ["--seed", "9"]
        subprocess.run([str(launcher)], input=b"", timeout=4, check=True)
        assert (repo / "arguments").read_text().splitlines() == base
    finally:
        os.close(master)
        os.close(terminal)
