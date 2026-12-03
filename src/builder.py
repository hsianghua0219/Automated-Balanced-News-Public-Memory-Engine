"""Build static JSON artifacts under docs/ without inventing missing editions."""
from __future__ import annotations

import json
import os
import re
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from zoneinfo import ZoneInfo

TAIPEI = ZoneInfo("Asia/Taipei")
EDITION_WINDOWS = {"morning": (6, 12), "noon": (12, 18), "evening": (18, 23), "night": (23, 24)}


def _write_json(path: Path, value: Any) -> None:
    """Validate serialization before atomically replacing the destination JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _published(item: Mapping[str, Any]) -> datetime | None:
    value = item.get("published_at")
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else None
    except ValueError:
        return None


def build_artifacts(stories: Iterable[Mapping[str, Any]], docs_dir: str | Path, *, now: datetime | None = None,
                    quota_status: Mapping[str, Any] | None = None, entity_index: Mapping[str, Any] | None = None,
                    edition_limits: Mapping[str, int] | None = None) -> dict[str, int]:
    """Write validated, atomically replaced public JSON artifacts."""
    root = Path(docs_dir)
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    taipei_now = current.astimezone(TAIPEI)
    published = [dict(s) for s in stories if s.get("status") == "publish"]
    published.sort(key=lambda s: _published(s) or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    _write_json(root / "live.json", {"generated_at": current.isoformat(), "items": published})
    counts = {"live": len(published), "editions": 0, "profiles": 0}
    timed = [(s, _published(s).astimezone(TAIPEI)) for s in published if _published(s) is not None]
    for name, (start_hour, end_hour) in EDITION_WINDOWS.items():
        cutoff = taipei_now.replace(hour=start_hour, minute=0, second=0, microsecond=0)
        if taipei_now.hour < start_hour:
            cutoff -= timedelta(days=1)
        close = taipei_now.replace(hour=end_hour % 24, minute=0, second=0, microsecond=0)
        if end_hour == 24:
            close += timedelta(days=1)
        selected = [s for s, dt in timed if cutoff <= dt < close]
        cap = (edition_limits or {}).get(name)
        if isinstance(cap, int) and cap >= 0:
            selected = selected[:cap]
        if selected:
            _write_json(root / "editions" / f"{name}.json", {"edition": name, "timezone": "Asia/Taipei", "generated_at": current.isoformat(), "items": selected})
            counts["editions"] += 1
    periods = {"daily": (taipei_now.date(), taipei_now - timedelta(days=1)), "weekly": (None, taipei_now - timedelta(days=7)), "monthly": (None, taipei_now - timedelta(days=30)), "yearly": (None, taipei_now - timedelta(days=365))}
    for name, (exact_date, lower) in periods.items():
        selected = [s for s, dt in timed if (dt.date() == exact_date if exact_date else dt >= lower)]
        if selected:
            cap = (edition_limits or {}).get(name)
            if isinstance(cap, int) and cap >= 0:
                selected = selected[:cap]
            _write_json(root / "editions" / f"{name}.json", {"edition": name, "timezone": "Asia/Taipei", "generated_at": current.isoformat(), "items": selected})
            counts["editions"] += 1
    if entity_index is not None:
        entities = entity_index.get("entities", [])
        profile_dir = root / "people"
        ids: set[str] = set()
        if isinstance(entities, list):
            for entity in entities:
                entity_id = entity.get("id")
                if not isinstance(entity_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", entity_id) or entity_id in ids:
                    continue
                ids.add(entity_id)
                profile = {k: entity[k] for k in ("id", "display_name", "aliases", "jurisdiction", "roles", "records") if k in entity}
                _write_json(profile_dir / f"{entity_id}.json", profile)
                counts["profiles"] += 1
    if quota_status is not None:
        _write_json(root / "quota.json", dict(quota_status))
    return counts
