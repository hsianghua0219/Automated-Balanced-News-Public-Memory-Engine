#!/usr/bin/env python3
"""Main pipeline entry point for live updates and scheduled editions."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from ai_editor import AIEditor
from builder import build_artifacts
from fetcher import fetch_rss
from quota_manager import QuotaManager

ROOT = Path(__file__).resolve().parents[1]
TAIPEI_TIMEZONES = "Asia/Taipei"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") -> dict[str, Any]:
        return json.load(file)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_sources(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, list):
        return []
    return [source for source in sources if isinstance(source, dict) and source.get("enabled") is not False]


def fetch_items(sources: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in sources:
        for item in fetch_rss(source):
            canonical = str(item.get("url") or "").strip()
            if not canonical or canonical in seen:
                continue
            seen.add(canonical)
            normalized = dict(item)
            normalized["id"] = canonical
            normalized["event_id"] = canonical
            normalized["publisher_id"] = str(source.get("id") or "")
            items.append(normalized)
    return items


def _published(item: Mapping[str, Any]) -> datetime | None:
    raw = item.get("published_at")
    if not raw:
        return None
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return value if value.tzinfo else None
    except ValueError:
        return None


def merge_editor_output(items: list[dict[str, Any]], stories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    source_by_id = {str(item.get("id")): item for item in items}
    for story in stories:
        if not isinstance(story, dict):
            continue
        event_id = str(story.get("event_id") or "")
        source = source_by_id.get(event_id)
        if source:
            story = dict(source) | dict(story)
            story["id"] = event_id
            story["event_id"] = event_id
        merged.append(story)
    return merged


def run(mode: str, gemini_key: str | None) -> dict[str, int]:
    now = datetime.now(timezone.utc)
    sources_path = ROOT / "config" / "rss_sources.json"
    prompt_path = ROOT / "config" / "system_prompt.md"
    entity_path = ROOT / "config" / "politicians.json"
    quota_state = ROOT / "data" / "quota_state.json"

    policy: dict[str, Any] = {}
    policy_path = ROOT / "config" / "quota_policy.json"
    if policy_path.exists():
        policy = load_json(policy_path)

    quota = QuotaManager(quota_state, policy)
    quota_status = quota.status(ROOT)
    quota.write_status(ROOT / "docs" / "data" / "system_status.json", ROOT)

    sources = load_sources(sources_path)
    items = fetch_items(sources)

    stories: list[dict[str, Any]] = []
    if items:
        if gemini_key:
            os.environ.setdefault("GEMINI_API_KEY", gemini_key)
            editor = AIEditor(str(prompt_path), quota)
            stories = editor.edit_batch(items, str(ROOT))
        else:
            stories = [{
                "status": "hold",
                "event_id": str(item.get("id") or ""),
                "category": str(item.get("category") or "rss"),
                "headline": str(item.get("title") or "來源標題待編輯"),
                "summary": str(item.get("summary") or "未提供摘要；等待 GEMINI_API_KEY 後進行證據約束編輯。"),
                "reason": "gemini_key_missing",
                "source_ids": [str(item.get("id") or "")],
            } for item in items]

    merged = merge_editor_output(items, stories)
    entity_index = load_json(entity_path) if entity_path.exists() else {"entities": []}

    raw_path = ROOT / "data" / "stories.json"
    atomic_write_json(raw_path, {
        "generated_at": now.isoformat(),
        "mode": mode,
        "timezone": TAIPEI_TIMEZONES,
        "items": merged,
    })

    edition_limits = load_json(ROOT / "config" / "edition_limits.json") if (ROOT / "config" / "edition_limits.json").exists() else None
    if mode == "live":
        limit = edition_limits.get("live") if isinstance(edition_limits, dict) else None
        if isinstance(limit, int) and limit >= 0:
            merged = merged[:limit]

    counts = build_artifacts(
        merged,
        ROOT / "docs" / "data",
        now=now,
        quota_status=quota.status(ROOT).as_dict(),
        entity_index=entity_index,
        edition_limits=edition_limits if isinstance(edition_limits, dict) else None,
    )
    quota.write_status(ROOT / "docs" / "data" / "system_status.json", ROOT)
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Balanced news static publication pipeline")
    parser.add_argument("--mode", choices=["live", "morning", "noon", "evening", "night"], default="live")
    parser.add_argument("--gemini-api-key", default=None, help="Optional direct key; prefer GEMINI_API_KEY")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    key = args.gemini_api_key or os.getenv("GEMINI_API_KEY")
    counts = run(args.mode, key)
    print(json.dumps({"mode": args.mode, "counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
