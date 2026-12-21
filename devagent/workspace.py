from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .models import TestArtifact

IGNORED_DIRS = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache"}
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
        candidate = Path(relative_path.strip())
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

    def read_text(
        self,
        relative_path: str,
        *,
        start_line: int = 1,
        end_line: int = 0,
        max_chars: int = 8000,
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
        selected = lines[start - 1 : resolved_end] if total_lines else []
        joined = "\n".join(selected)
        truncated = False
        if len(joined) > max_chars:
            joined = joined[:max_chars]
            truncated = True
            actual_lines = joined.count("\n") + 1
            resolved_end = min(resolved_end, start + actual_lines - 1)
        return ReadResult(
            path=relative_path,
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
        return {
            "path": target.relative_to(self.root).as_posix(),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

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
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=str(self.root),
                env=self._sanitized_env(),
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            exit_code: int | None = completed.returncode
            stdout_raw = completed.stdout
            stderr_raw = completed.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            stdout_raw = exc.stdout if isinstance(exc.stdout, bytes) else None
            stderr_raw = exc.stderr if isinstance(exc.stderr, bytes) else None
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
