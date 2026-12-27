from __future__ import annotations

import ast
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .models import TestArtifact

IGNORED_DIRS = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache", ".devagent"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}
ENV_ALLOWLIST = (
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "PATH",
    "PATHEXT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
)


class WorkspaceError(ValueError):
    pass


def _terminate_process_tree(process: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
    try:
        process.kill()
    except OSError:
        pass


@dataclass
class FileListResult:
    paths: list[str]
    truncated: bool


@dataclass
class ReadResult:
    path: str
    start_line: int
    end_line: int
    total_lines: int
    content: str
    truncated: bool
    sha256: str
    total_chars: int


@dataclass
class CommandResult:
    command: str
    exit_code: int | None
    timed_out: bool
    duration_ms: int
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "duration_ms": self.duration_ms,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "stdout_truncated": self.stdout_truncated,
            "stderr_truncated": self.stderr_truncated,
        }


def _decode_output(data: bytes | None) -> str:
    if not data:
        return ""
    for encoding in ("utf-8", sys.getfilesystemencoding(), "mbcs"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


class Workspace:
    def __init__(self, root: Path, *, max_output_chars: int = 12000) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_output_chars = max_output_chars

    def resolve(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise WorkspaceError("路径不能为空")
        raw_path = relative_path.strip()
        if raw_path.startswith("/") and not raw_path.startswith("//"):
            # grep_search/glob_search return virtual root paths such as /app.py.
            raw_path = raw_path.lstrip("/")
        candidate = Path(raw_path)
        if candidate.is_absolute() or candidate.drive:
            raise WorkspaceError(f"只允许工作区内的相对路径: {relative_path!r}")
        target = (self.root / candidate).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceError(f"路径越界，拒绝访问工作区之外: {relative_path!r}") from exc
        return target

    def _ignored(self, path: Path) -> bool:
        rel_parts = path.relative_to(self.root).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            return True
        return path.suffix.lower() in IGNORED_SUFFIXES

    def list_files(self, pattern: str = "**/*", *, limit: int = 200) -> FileListResult:
        pattern = (pattern or "**/*").strip()
        if pattern.startswith("..") or Path(pattern).is_absolute():
            raise WorkspaceError("pattern 必须是工作区内的相对 glob，例如 **/* 或 *.py")
        try:
            matches = list(self.root.glob(pattern))
        except (ValueError, OSError) as exc:
            raise WorkspaceError(f"无效的文件匹配模式 {pattern!r}: {exc}") from exc
        files: list[str] = []
        for path in matches:
            if not path.is_file() or self._ignored(path):
                continue
            files.append(path.relative_to(self.root).as_posix())
        files.sort()
        truncated = len(files) > limit
        return FileListResult(paths=files[:limit], truncated=truncated)

    def file_sha256(self, relative_path: str) -> str | None:
        try:
            target = self.resolve(relative_path)
            if not target.exists() or not target.is_file():
                return None
            return hashlib.sha256(target.read_bytes()).hexdigest()
        except (OSError, WorkspaceError):
            return None

    def line_count(self, relative_path: str) -> int | None:
        try:
            target = self.resolve(relative_path)
            if not target.exists() or not target.is_file():
                return None
            raw = target.read_bytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                return None
            return len(text.splitlines())
        except (OSError, WorkspaceError):
            return None

    def read_text(
        self,
        relative_path: str,
        *,
        start_line: int = 1,
        end_line: int = 0,
        max_chars: int = 50_000,
        max_lines: int = 2000,
    ) -> ReadResult:
        target = self.resolve(relative_path)
        if not target.exists():
            raise WorkspaceError(f"文件不存在: {relative_path}")
        if not target.is_file():
            raise WorkspaceError(f"不是普通文件: {relative_path}")
        raw = target.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"文件不是 UTF-8 文本: {relative_path}") from exc
        lines = text.splitlines()
        total_lines = len(lines)
        start = max(1, int(start_line or 1))
        if start > total_lines and total_lines > 0:
            raise WorkspaceError(f"start_line={start} 超出文件总行数 {total_lines}")
        resolved_end = int(end_line) if end_line and int(end_line) > 0 else total_lines
        resolved_end = min(max(resolved_end, start), total_lines)
        truncated = False
        if max_lines and max_lines > 0:
            line_limit_end = start + max_lines - 1
            if resolved_end > line_limit_end:
                resolved_end = line_limit_end
                truncated = True
        selected = lines[start - 1 : resolved_end] if total_lines else []
        joined = "\n".join(selected)
        if len(joined) > max_chars:
            joined = joined[:max_chars]
            truncated = True
            actual_lines = joined.count("\n") + 1
            resolved_end = min(resolved_end, start + actual_lines - 1)
        return ReadResult(
            path=target.relative_to(self.root).as_posix(),
            start_line=start,
            end_line=resolved_end if selected else 0,
            total_lines=total_lines,
            content=joined,
            truncated=truncated,
            sha256=hashlib.sha256(raw).hexdigest(),
            total_chars=len(text),
        )

    def write_text(self, relative_path: str, content: str) -> dict:
        if not isinstance(content, str):
            raise WorkspaceError("content 必须是字符串")
        payload = content.encode("utf-8")
        if len(payload) > 300_000:
            raise WorkspaceError("单次写入超过 300000 字节上限")
        target = self.resolve(relative_path)
        if target.exists() and target.is_dir():
            raise WorkspaceError(f"目标路径是目录: {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        normalized = target.relative_to(self.root).as_posix()
        self.invalidate_file_index(normalized)
        return {
            "path": normalized,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def _file_index_path(self) -> Path:
        return self.root / ".devagent" / "file_index.json"

    def _load_file_index(self) -> dict:
        path = self._file_index_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("files"), dict):
                return payload
        except (OSError, ValueError):
            pass
        return {"version": 1, "files": {}}

    def _save_file_index(self, payload: dict) -> None:
        path = self._file_index_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def invalidate_file_index(self, relative_path: str | None = None) -> None:
        path = self._file_index_path()
        if not path.exists():
            return
        payload = self._load_file_index()
        files = payload.get("files", {})
        if relative_path is None:
            payload["files"] = {}
        else:
            try:
                key = self.resolve(relative_path).relative_to(self.root).as_posix()
            except WorkspaceError:
                key = str(relative_path).replace("\\", "/")
            files.pop(key, None)
        self._save_file_index(payload)

    def file_structure(self, relative_path: str) -> dict:
        target = self.resolve(relative_path)
        if not target.exists():
            raise WorkspaceError(f"文件不存在: {relative_path}")
        if not target.is_file():
            raise WorkspaceError(f"不是普通文件: {relative_path}")
        key = target.relative_to(self.root).as_posix()
        payload = self._load_file_index()
        files = payload.setdefault("files", {})
        cached = files.get(key)
        if isinstance(cached, dict):
            result = dict(cached)
            result["cached"] = True
            return result
        raw = target.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"文件不是 UTF-8 文本: {relative_path}") from exc
        structure = {
            "path": key,
            "total_lines": len(text.splitlines()),
            "functions": [],
            "classes": [],
            "imports": [],
            "sha256": hashlib.sha256(raw).hexdigest()[:12],
        }
        if target.suffix.lower() == ".py":
            try:
                tree = ast.parse(text)
            except SyntaxError as exc:
                structure["parse_error"] = f"SyntaxError line {exc.lineno}: {exc.msg}"
            else:
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        structure["functions"].append(
                            {
                                "name": node.name,
                                "start_line": node.lineno,
                                "end_line": getattr(node, "end_lineno", node.lineno),
                            }
                        )
                    elif isinstance(node, ast.ClassDef):
                        structure["classes"].append(
                            {
                                "name": node.name,
                                "start_line": node.lineno,
                                "end_line": getattr(node, "end_lineno", node.lineno),
                                "methods": [
                                    item.name
                                    for item in node.body
                                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                                ],
                            }
                        )
                    elif isinstance(node, ast.Import):
                        structure["imports"].extend(alias.name for alias in node.names)
                    elif isinstance(node, ast.ImportFrom):
                        module = ("." * node.level) + (node.module or "")
                        structure["imports"].append(module)
        files[key] = structure
        self._save_file_index(payload)
        result = dict(structure)
        result["cached"] = False
        return result

    def _sanitized_env(self) -> dict[str, str]:
        env = {key: os.environ[key] for key in ENV_ALLOWLIST if key in os.environ}
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def run_command(
        self,
        command: str,
        *,
        timeout_seconds: int = 30,
        max_output_chars: int | None = None,
    ) -> CommandResult:
        command = (command or "").strip()
        if not command:
            raise WorkspaceError("命令不能为空")
        if len(command) > 4000:
            raise WorkspaceError("命令过长（上限 4000 字符）")
        timeout = max(1, min(int(timeout_seconds or 30), 120))
        cap = max_output_chars or self.max_output_chars
        started = time.perf_counter()
        timed_out = False
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        popen_kwargs: dict[str, object] = {}
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        stdout_raw: bytes | None = None
        stderr_raw: bytes | None = None
        exit_code: int | None = None
        # Use temporary files instead of pipes: on Windows a background/orphan
        # child that inherits the pipe write handle would otherwise block
        # communicate()/EOF waiting even after the shell exits or is killed.
        try:
            with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
                process = subprocess.Popen(
                    command,
                    shell=True,
                    cwd=str(self.root),
                    env=self._sanitized_env(),
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    creationflags=creationflags,
                    **popen_kwargs,
                )
                try:
                    process.wait(timeout=timeout)
                    exit_code = process.returncode
                except subprocess.TimeoutExpired:
                    timed_out = True
                    exit_code = None
                    _terminate_process_tree(process)
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass
                try:
                    stdout_file.seek(0)
                    stdout_raw = stdout_file.read()
                    stderr_file.seek(0)
                    stderr_raw = stderr_file.read()
                except OSError:
                    pass
        finally:
            self.invalidate_file_index()
        duration_ms = int((time.perf_counter() - started) * 1000)
        stdout = _decode_output(stdout_raw)
        stderr = _decode_output(stderr_raw)
        stdout_truncated = len(stdout) > cap
        stderr_truncated = len(stderr) > cap
        if stdout_truncated:
            stdout = stdout[:cap] + f"\n...[已截断，原始长度 {len(stdout)} 字符]"
        if stderr_truncated:
            stderr = stderr[:cap] + f"\n...[已截断，原始长度 {len(stderr)} 字符]"
        return CommandResult(
            command=command,
            exit_code=exit_code,
            timed_out=timed_out,
            duration_ms=duration_ms,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
        )

    def manifest(self, *, limit: int = 200) -> list[TestArtifact]:
        artifacts: list[TestArtifact] = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or self._ignored(path):
                continue
            raw = path.read_bytes()
            artifacts.append(
                TestArtifact(
                    path=path.relative_to(self.root).as_posix(),
                    bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
            if len(artifacts) >= limit:
                break
        return artifacts
