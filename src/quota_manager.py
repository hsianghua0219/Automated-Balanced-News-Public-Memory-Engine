"""Local quota accounting and graceful degradation for the news pipeline."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Mapping


@dataclass(frozen=True)
class QuotaStatus:
    date: str
    used: int
    limit: int | None
    remaining: int | None
    ratio_remaining: float | None
    mode: str
    storage_bytes: int
    storage_limit_bytes: int | None

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class QuotaManager:
    """Atomic local JSON counter; limits are configuration-only (never guessed).

    ``policy`` may define ``daily_ai_calls`` and ``storage_limit_bytes``. Set
    ``state_path`` to a writable local file; this is intentionally not a hosted
    quota service and concurrent processes should use separate state files.
    """

    def __init__(self, state_path: str | Path, policy: Mapping[str, Any] | None = None):
        self.state_path = Path(state_path)
        self.policy = dict(policy or {})
        self._lock = RLock()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, data: Mapping[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".quota-", dir=str(self.state_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _today_record(self) -> dict[str, Any]:
        data = self._read()
        today = date.today().isoformat()
        if data.get("date") != today:
            data = {"date": today, "ai_calls": 0}
        return data

    def storage_bytes(self, root: str | Path) -> int:
        total = 0
        base = Path(root)
        if not base.exists():
            return 0
        for path in base.rglob("*"):
            try:
                if path.is_file() and not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                continue
        return total

    def status(self, storage_root: str | Path = ".") -> QuotaStatus:
        with self._lock:
            data = self._today_record()
            limit = self.policy.get("daily_ai_calls")
            limit = int(limit) if isinstance(limit, int) and limit >= 0 else None
            used = max(0, int(data.get("ai_calls", 0)))
            remaining = max(0, limit - used) if limit is not None else None
            ratio = remaining / limit if limit else (0.0 if limit == 0 else None)
            storage_limit = self.policy.get("storage_limit_bytes")
            storage_limit = int(storage_limit) if isinstance(storage_limit, int) and storage_limit >= 0 else None
            size = self.storage_bytes(storage_root)
            if remaining == 0 or (storage_limit is not None and size >= storage_limit):
                mode = "official_rss_only"
            elif ratio is not None and ratio < 0.20:
                mode = "essential_only"
            else:
                mode = "normal"
            return QuotaStatus(data["date"], used, limit, remaining, ratio, mode, size, storage_limit)

    def can_call_ai(self, storage_root: str | Path = ".") -> bool:
        return self.status(storage_root).mode == "normal"

    def record_ai_call(self, count: int = 1) -> QuotaStatus:
        if count < 1:
            raise ValueError("count must be positive")
        with self._lock:
            data = self._today_record()
            limit = self.policy.get("daily_ai_calls")
            if isinstance(limit, int) and limit >= 0 and data.get("ai_calls", 0) + count > limit:
                raise RuntimeError("Configured daily AI quota would be exceeded")
            data["ai_calls"] = int(data.get("ai_calls", 0)) + count
            self._write(data)
            return self.status()

    def write_status(self, output_path: str | Path, storage_root: str | Path = ".") -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.status(storage_root).as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
