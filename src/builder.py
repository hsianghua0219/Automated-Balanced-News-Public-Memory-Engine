"""Build static JSON artifacts under docs/ without inventing missing editions."""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from zoneinfo import ZoneInfo

TAIPEI = ZoneInfo("Asia/Taipei")
EDITION_WINDOWS = {"morning": (6, 12), "noon": (12, 18), "evening": (18, 23), "night": (23, 24)}
ARCHIVE_WINDOWS = {"daily", "weekly", "monthly", "yearly"}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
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


def _edition_payload(name: str, selected: list[dict[str, Any]], current: datetime) -> dict[str, Any]:
    """Provide both full articles and a lightweight, evidence-derived digest."""
    highlights = [
        {"headline": str(item.get("headline") or item.get("title") or "未命名報導"),
         "summary": str(item.get("summary") or item.get("standfirst") or ""),
         "event_id": str(item.get("event_id") or item.get("id") or "")}
        for item in selected[:5]
    ]
    return {"edition": name, "timezone": "Asia/Taipei", "generated_at": current.isoformat(),
            "summary": {"title": f"{name}刊重點摘要", "item_count": len(selected), "highlights": highlights},
            "items": selected}


def build_artifacts(stories: Iterable[Mapping[str, Any]], docs_dir: str | Path, *, now: datetime | None = None,
                    quota_status: Mapping[str, Any] | None = None, entity_index: Mapping[str, Any] | None = None,
                    edition_limits: Mapping[str, int] | None = None) -> dict[str, int]:
    """Write atomic, static JSON artifacts and always materialize all four slots."""
    root = Path(docs_dir)
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    taipei_now = current.astimezone(TAIPEI)
    published = [dict(story) for story in stories if story.get("status") == "publish"]
    published.sort(key=lambda story: _published(story) or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    _write_json(root / "live.json", {"generated_at": current.isoformat(), "items": published})
    counts = {"live": len(published), "editions": 0, "profiles": 0}
    timed = [(story, _published(story).astimezone(TAIPEI)) for story in published if _published(story) is not None]

    for name, (start_hour, end_hour) in EDITION_WINDOWS.items():
        cutoff = taipei_now.replace(hour=start_hour, minute=0, second=0, microsecond=0)
        if taipei_now.hour < start_hour:
            cutoff -= timedelta(days=1)
        close = taipei_now.replace(hour=end_hour % 24, minute=0, second=0, microsecond=0)
        if end_hour == 24:
            close += timedelta(days=1)
        selected = [story for story, dt in timed if cutoff <= dt < close]
        cap = (edition_limits or {}).get(name)
        if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 0:
            selected = selected[:cap]
        _write_json(root / "editions" / f"{name}.json", _edition_payload(name, selected, current))
        counts["editions"] += 1

    periods = {
        "daily": (taipei_now.date(), taipei_now - timedelta(days=1)),
        "weekly": (None, taipei_now - timedelta(days=7)),
        "monthly": (None, taipei_now - timedelta(days=30)),
        "yearly": (None, taipei_now - timedelta(days=365)),
    }
    for name, (exact_date, lower) in periods.items():
        selected = [story for story, dt in timed if (dt.date() == exact_date if exact_date else dt >= lower)]
        cap = (edition_limits or {}).get(name)
        if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 0:
            selected = selected[:cap]
        # Archives are separately grouped and may be empty; writing an explicit
        # empty payload prevents stale prior-period content from masquerading as current.
        _write_json(root / "editions" / f"{name}.json", _edition_payload(name, selected, current))
        counts["editions"] += 1

    if entity_index is not None:
        entities = entity_index.get("entities", [])
        profile_dir = root / "people"
        ids: set[str] = set()
        if isinstance(entities, list):
            for entity in entities:
                if not isinstance(entity, Mapping):
                    continue
                entity_id = entity.get("id")
                if not isinstance(entity_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", entity_id) or entity_id in ids:
                    continue
                ids.add(entity_id)
                profile = {key: entity[key] for key in ("id", "display_name", "aliases", "jurisdiction", "roles", "records") if key in entity}
                _write_json(profile_dir / f"{entity_id}.json", profile)
                counts["profiles"] += 1
    if quota_status is not None:
        _write_json(root / "quota.json", dict(quota_status))
    return counts
