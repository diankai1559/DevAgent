from __future__ import annotations

import pytest

from devagent.workspace import Workspace, WorkspaceError


def test_workspace_confines_paths_and_handles_read_write(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    written = workspace.write_text("sub/hello.txt", "line1\nline2\n")
    assert written["bytes"] > 0
    assert workspace.read_text("sub/hello.txt").content == "line1\nline2"
    partial = workspace.read_text("sub/hello.txt", start_line=2, end_line=2)
    assert partial.content == "line2" and partial.end_line == 2 and partial.total_lines == 2
    assert workspace.list_files("**/*.txt").paths == ["sub/hello.txt"]

    for bad in ("../escape.txt", "..\\escape.txt", str(tmp_path / "abs.txt")):
        with pytest.raises(WorkspaceError):
            workspace.write_text(bad, "no")
        with pytest.raises(WorkspaceError):
            workspace.read_text(bad)
    with pytest.raises(WorkspaceError):
        workspace.list_files("../*")
    assert not (tmp_path / "escape.txt").exists()


def test_command_environment_is_sanitized_and_output_is_captured(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-value")
    monkeypatch.setenv("DEVAGENT_UNRELATED_SECRET", "top-secret")
    workspace = Workspace(tmp_path / "ws")
    result = workspace.run_command(
        'python -c "import os; print(os.environ.get(\'DEEPSEEK_API_KEY\', \'MISSING\')); '
        'print(os.environ.get(\'DEVAGENT_UNRELATED_SECRET\', \'MISSING\'))"'
    )
    assert result.exit_code == 0
    assert result.timed_out is False
    assert result.stdout.splitlines() == ["MISSING", "MISSING"]
    assert "sk-secret-value" not in result.stdout
    assert "top-secret" not in result.stdout

    drive = workspace.run_command("echo %SystemDrive%")
    assert drive.exit_code == 0
    assert drive.stdout.strip().upper().startswith("C:")
    assert not (workspace.root / "%SystemDrive%").exists()


def test_manifest_ignores_caches_and_records_hashes(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    workspace.write_text("a.txt", "abc")
    workspace.write_text("__pycache__/x.pyc", "ignored")
    workspace.write_text(".pytest_cache/readme.md", "ignored")
    manifest = workspace.manifest()
    assert [item.path for item in manifest] == ["a.txt"]
    assert manifest[0].bytes == 3
    assert len(manifest[0].sha256) == 64
