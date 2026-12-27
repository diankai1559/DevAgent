from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def to_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(value, ensure_ascii=False, indent=indent, default=_json_default)


class EventLogger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0
        if self.path.exists():
            try:
                with self.path.open("r", encoding="utf-8") as existing:
                    self._seq = sum(1 for line in existing if line.strip())
            except OSError:
                self._seq = 0
        self._handle = self.path.open("a", encoding="utf-8", newline="\n")

    def log(self, event: str, **data: Any) -> tuple[int, str]:
        with self._lock:
            self._seq += 1
            seq = self._seq
            record = {"seq": seq, "ts": utc_now(), "event": event, **data}
            self._handle.write(to_json(record) + "\n")
            self._handle.flush()
            return seq, f"{self.path.name}#{seq}"

    def close(self) -> None:
        with self._lock:
            if not self._handle.closed:
                self._handle.close()
