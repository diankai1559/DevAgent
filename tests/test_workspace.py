from __future__ import annotations

import time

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


def test_file_structure_uses_ast_cache_and_write_invalidates(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    workspace.write_text(
        "pkg/mod.py",
        "import os\n"
        "from pathlib import Path\n"
        "class Greeter:\n"
        "    def greet(self):\n"
        "        return 'hi'\n"
        "def helper(value):\n"
        "    return value\n",
    )
    first = workspace.file_structure("pkg/mod.py")
    assert first["cached"] is False
    assert first["total_lines"] == 7
    assert first["imports"] == ["os", "pathlib"]
    assert first["classes"][0]["name"] == "Greeter"
    assert first["classes"][0]["start_line"] == 3 and first["classes"][0]["end_line"] == 5
    assert first["classes"][0]["methods"] == ["greet"]
    assert first["functions"] == [{"name": "helper", "start_line": 6, "end_line": 7}]
    assert (workspace.root / ".devagent" / "file_index.json").exists()

    second = workspace.file_structure("pkg/mod.py")
    assert second["cached"] is True
    assert second["sha256"] == first["sha256"]

    workspace.write_text("pkg/mod.py", "def replacement():\n    return 2\n")
    third = workspace.file_structure("pkg/mod.py")
    assert third["cached"] is False
    assert third["functions"] == [{"name": "replacement", "start_line": 1, "end_line": 2}]
    assert third["classes"] == []
    assert [item.path for item in workspace.manifest()] == ["pkg/mod.py"]

    workspace.write_text("broken.py", "def oops(:\n    pass\n")
    broken = workspace.file_structure("broken.py")
    assert "parse_error" in broken
    assert broken["functions"] == []


def test_run_command_conservatively_invalidates_file_structure_cache(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    workspace.write_text("pkg/mod.py", "def before():\n    return 1\n")
    first = workspace.file_structure("pkg/mod.py")
    assert first["cached"] is False
    assert workspace.file_structure("pkg/mod.py")["cached"] is True

    command = (
        "python -c \"from pathlib import Path; "
        "Path('pkg/mod.py').write_text('def after():\\n    return 2\\n', encoding='utf-8')\""
    )
    result = workspace.run_command(command)
    assert result.exit_code == 0

    after = workspace.file_structure("pkg/mod.py")
    assert after["cached"] is False
    assert after["functions"] == [{"name": "after", "start_line": 1, "end_line": 2}]
    assert after["classes"] == []


def test_run_command_timeout_kills_child_process_holding_pipes(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    command = (
        'python -c "import subprocess,sys,pathlib,time; '
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "pathlib.Path('child.pid').write_text(str(p.pid)); time.sleep(60)\""
    )
    started = time.perf_counter()
    result = workspace.run_command(command, timeout_seconds=1)
    elapsed = time.perf_counter() - started
    assert result.timed_out is True
    assert elapsed < 8
    assert (workspace.root / "child.pid").exists()


def test_run_command_returns_when_background_child_outlives_shell(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    started = time.perf_counter()
    result = workspace.run_command(
        'start /b python -c "import time; time.sleep(5)"',
        timeout_seconds=2,
    )
    elapsed = time.perf_counter() - started
    # Old pipe-based communicate() could hang indefinitely when a detached
    # background child kept the inherited stdout/stderr pipe opens.
    assert elapsed < 8
    assert result.timed_out is False
    assert result.exit_code == 0
