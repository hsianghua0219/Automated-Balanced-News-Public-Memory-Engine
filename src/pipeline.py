#!/usr/bin/env python3
"""News ingestion and static publishing pipeline.

The pipeline never invents reporting: if Gemini is unavailable, verified official
RSS items may be rendered as clearly labelled source-original announcements.
"""
from __future__ import annotations

import argparse
import json
import logging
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
LOG = logging.getLogger("news_pipeline")
OFFICIAL_KINDS = {"government", "government_health", "government_antifraud", "government_justice", "government_charity_registry"}


def load_json(path: Path) -> Any:
    """Load JSON (using an explicit file handle; errors are not hidden)."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_sources(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, list):
        raise ValueError(f"Invalid source configuration: {path}")
    return [s for s in sources if isinstance(s, dict) and s.get("enabled") is not False]


def fetch_items(sources: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    source_count = 0
    for source in sources:
        source_count += 1
        source_id = str(source.get("id") or "unknown")
        try:
            fetched = fetch_rss(source, timeout=int(source.get("timeout_seconds", 8)))
        except Exception:
            LOG.exception("RSS source failed; skipping source_id=%s", source_id)
            continue
        LOG.info("RSS source_id=%s fetched=%d", source_id, len(fetched))
        for item in fetched:
            canonical = str(item.get("url") or "").strip()
            if not canonical or canonical in seen:
                continue
            seen.add(canonical)
            normalized = dict(item)
            normalized["id"] = canonical
            normalized["event_id"] = canonical
            normalized["publisher_id"] = source_id
            normalized["source_kind"] = str(source.get("kind") or "media")
            normalized["source_homepage"] = str(source.get("homepage") or "")
            normalized["source_enabled"] = bool(source.get("enabled", True))
            items.append(normalized)
    LOG.info("RSS scan complete sources=%d unique_items=%d", source_count, len(items))
    return items


def official_rss_fallback(items: Iterable[Mapping[str, Any]], reason: str) -> list[dict[str, Any]]:
    """Publish only sourced official notices, explicitly as unedited RSS originals."""
    stories: list[dict[str, Any]] = []
    for item in items:
        kind = str(item.get("source_kind") or "")
        if kind not in OFFICIAL_KINDS:
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        if not title or not url.startswith("https://"):
            continue
        source_id = str(item.get("id") or url)
        publisher = str(item.get("publisher") or "官方來源")
        summary = str(item.get("summary") or "來源 RSS 未提供摘要；請開啟官方原文查閱完整內容。")
        stories.append({
            "status": "publish",
            "event_id": source_id,
            "id": source_id,
            "category": "官方原始公告（未經 AI 編輯）",
            "headline": title,
            "summary": summary,
            "published_at": item.get("published_at") or "",
            "timeline": [],
            "verified_facts": [],
            "claims_a": [],
            "claims_b": [],
            "unknowns": ["此項為官方 RSS 原始公告直出，未經 AI 編輯或獨立查證。"],
            "source_ids": [source_id],
            "sources": [{"publisher": publisher, "url": url}],
            "official_rss_fallback": True,
            "fallback_reason": reason,
            "one_sided_warning": False,
            "icons": ["VERIFY"],
            "charts": [],
            "people": [],
            "pure_political": False,
        })
    return stories


def merge_editor_output(items: list[dict[str, Any]], stories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach source metadata by exact event ID or validated source IDs."""
    source_by_id = {str(item.get("id")): item for item in items}
    merged: list[dict[str, Any]] = []
    for candidate in stories:
        if not isinstance(candidate, dict):
            continue
        story = dict(candidate)
        event_id = str(story.get("event_id") or "")
        source = source_by_id.get(event_id)
        if source is None:
            referenced = story.get("source_ids")
            if isinstance(referenced, list):
                source = next((source_by_id.get(str(source_id)) for source_id in referenced if str(source_id) in source_by_id), None)
        if source:
            # Keep editorial fields but fill missing display/source metadata from the feed.
            story.setdefault("id", str(source.get("id") or ""))
            story.setdefault("event_id", str(source.get("id") or ""))
            story.setdefault("headline", source.get("title") or "")
            story.setdefault("published_at", source.get("published_at") or "")
            story.setdefault("sources", [{"publisher": source.get("publisher", "來源"), "url": source.get("url", "")}])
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
    quota.write_status(ROOT / "docs" / "data" / "system_status.json", ROOT)
    sources = load_sources(sources_path)
    items = fetch_items(sources)
    stories: list[dict[str, Any]] = []
    fallback_reason = ""

    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key
        if items:
            try:
                editor = AIEditor(str(prompt_path), quota)
                stories = editor.edit_batch(items, str(ROOT))
                if not any(s.get("status") == "publish" for s in stories if isinstance(s, dict)):
                    fallback_reason = "Gemini returned no publishable stories; official RSS fallback used"
                    LOG.warning(fallback_reason)
            except Exception as exc:
                fallback_reason = f"Gemini/API/editor failure: {type(exc).__name__}: {exc}"
                LOG.exception("Gemini editing failed; switching to official RSS fallback")
        else:
            fallback_reason = "No RSS items fetched; see per-source fetch logs"
            LOG.error(fallback_reason)
    else:
        fallback_reason = "GEMINI_API_KEY is not configured"
        LOG.warning("%s; using official RSS fallback", fallback_reason)

    merged = merge_editor_output(items, stories)
    if fallback_reason and not any(s.get("status") == "publish" for s in merged):
        merged.extend(official_rss_fallback(items, fallback_reason))
    if not items:
        LOG.error("No source items available; publishing an empty live feed is unavoidable. Verify enabled RSS endpoints and network access.")

    entity_index = load_json(entity_path) if entity_path.exists() else {"entities": []}
    atomic_write_json(ROOT / "data" / "stories.json", {
        "generated_at": now.isoformat(), "mode": mode, "timezone": TAIPEI_TIMEZONES, "items": merged,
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
    LOG.info("Published artifacts: %s", json.dumps(counts, ensure_ascii=False))
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Balanced news static publication pipeline")
    parser.add_argument("--mode", choices=["live", "morning", "noon", "evening", "night"], default="live")
    parser.add_argument("--gemini-api-key", default=None, help="Optional direct key; prefer GEMINI_API_KEY")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    key = args.gemini_api_key or os.getenv("GEMINI_API_KEY")
    counts = run(args.mode, key)
    print(json.dumps({"mode": args.mode, "counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
