#!/usr/bin/env python3
"""News ingestion and static publishing pipeline with local event clustering."""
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
from clusterer import cluster_articles
from fetcher import fetch_rss
from quota_manager import QuotaManager

ROOT = Path(__file__).resolve().parents[1]
TAIPEI_TIMEZONES = "Asia/Taipei"
LOG = logging.getLogger("news_pipeline")
OFFICIAL_KINDS = {"government", "government_health", "government_antifraud", "government_justice", "government_charity_registry"}


def load_json(path: Path) -> Any:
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
    if not isinstance(sources, list): raise ValueError(f"Invalid source configuration: {path}")
    return [s for s in sources if isinstance(s, dict) and s.get("enabled") is not False]


def fetch_items(sources: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    source_count = 0
    for source in sources:
        source_count += 1
        source_id = str(source.get("id") or "unknown")
        try:
            fetched = fetch_rss(source, timeout=int(source.get("timeout_seconds", 8)), max_items=int(source.get("max_items", 100)))
        except Exception:
            LOG.exception("RSS source failed; skipping source_id=%s", source_id)
            continue
        LOG.info("RSS source_id=%s fetched=%d", source_id, len(fetched))
        for item in fetched:
            canonical = str(item.get("url") or "").strip()
            if not canonical or canonical in seen: continue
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
    stories: list[dict[str, Any]] = []
    for item in items:
        if str(item.get("source_kind") or "") not in OFFICIAL_KINDS: continue
        title, url = str(item.get("title") or "").strip(), str(item.get("url") or "").strip()
        if not title or not url.startswith("https://"): continue
        source_id = str(item.get("id") or url)
        stories.append({"status":"publish","event_id":source_id,"id":source_id,"category":"官方原始公告（未經 AI 編輯）","headline":title,"summary":str(item.get("summary") or "來源 RSS 未提供摘要；請開啟官方原文查閱完整內容。"),"published_at":item.get("published_at") or "","timeline":[],"verified_facts":[],"claims_a":[],"claims_b":[],"unknowns":["官方 RSS 原始公告直出，未經 AI 編輯或獨立查證。"],"source_ids":[source_id],"sources":[{"publisher":item.get("publisher","官方來源"),"url":url}],"official_rss_fallback":True,"fallback_reason":reason,"one_sided_warning":False,"icons":["VERIFY"],"charts":[],"people":[],"pure_political":False})
    return stories


def merge_editor_output(bundles: list[dict[str, Any]], stories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_event = {str(bundle.get("event_id") or bundle.get("id")): bundle for bundle in bundles}
    merged: list[dict[str, Any]] = []
    for candidate in stories:
        if not isinstance(candidate, dict): continue
        story = dict(candidate)
        bundle = by_event.get(str(story.get("event_id") or ""))
        if bundle:
            story.setdefault("id", bundle["id"])
            story.setdefault("event_id", bundle["event_id"])
            story.setdefault("published_at", bundle.get("published_at", ""))
            story.setdefault("sources", bundle.get("sources", []))
            story.setdefault("source_ids", bundle.get("source_ids", []))
            story["publisher_count"] = bundle.get("publisher_count", 1)
            story["is_viral_breakout"] = bundle.get("is_viral_breakout", False)
        merged.append(story)
    return merged


def run(mode: str, gemini_key: str | None) -> dict[str, int]:
    now = datetime.now(timezone.utc)
    sources_path, prompt_path = ROOT / "config/rss_sources.json", ROOT / "config/system_prompt.md"
    entity_path, quota_state = ROOT / "config/politicians.json", ROOT / "data/quota_state.json"
    policy_path = ROOT / "config/quota_policy.json"
    policy = load_json(policy_path) if policy_path.exists() else {}
    quota = QuotaManager(quota_state, policy)
    quota.write_status(ROOT / "docs/data/system_status.json", ROOT)

    raw_items = fetch_items(load_sources(sources_path))
    bundles = cluster_articles(raw_items)
    LOG.info("Local pre-clustering: raw_items=%d event_bundles=%d", len(raw_items), len(bundles))
    for bundle in bundles[:20]:
        LOG.info("Event bundle id=%s publishers=%d viral=%s official=%s", bundle["id"], bundle["publisher_count"], bundle["is_viral_breakout"], bundle["has_official_source"])

    stories: list[dict[str, Any]] = []
    fallback_reason = ""
    if gemini_key and bundles:
        os.environ["GEMINI_API_KEY"] = gemini_key
        try:
            editor = AIEditor(str(prompt_path), quota)
            stories = editor.edit_batch(bundles, str(ROOT))
            if not any(item.get("status") == "publish" for item in stories if isinstance(item, dict)):
                fallback_reason = "Gemini returned no publishable stories"
                LOG.warning(fallback_reason)
        except Exception as exc:
            fallback_reason = f"Gemini/API/editor failure: {type(exc).__name__}: {exc}"
            LOG.exception("Gemini editing failed; switching to official RSS fallback")
    elif not gemini_key:
        fallback_reason = "GEMINI_API_KEY is not configured"
        LOG.warning("%s; using official RSS fallback", fallback_reason)
    else:
        fallback_reason = "No RSS items fetched"
        LOG.error("%s; no event bundles were created", fallback_reason)

    merged = merge_editor_output(bundles, stories)
    if fallback_reason and not any(item.get("status") == "publish" for item in merged):
        fallback = official_rss_fallback(raw_items, fallback_reason)
        LOG.info("Official RSS fallback candidates=%d", len(fallback))
        merged.extend(fallback)
    if not raw_items:
        LOG.error("No source items available; verify enabled feeds and network access")

    entities = load_json(entity_path) if entity_path.exists() else {"entities": []}
    atomic_write_json(ROOT / "data/stories.json", {"generated_at":now.isoformat(),"mode":mode,"timezone":TAIPEI_TIMEZONES,"items":merged})
    limits_path = ROOT / "config/edition_limits.json"
    edition_limits = load_json(limits_path) if limits_path.exists() else None
    if mode == "live" and isinstance(edition_limits, dict) and isinstance(edition_limits.get("live"), int):
        merged = merged[:max(0, edition_limits["live"])]
    counts = build_artifacts(merged, ROOT / "docs/data", now=now, quota_status=quota.status(ROOT).as_dict(), entity_index=entities, edition_limits=edition_limits if isinstance(edition_limits, dict) else None)
    quota.write_status(ROOT / "docs/data/system_status.json", ROOT)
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
    counts = run(args.mode, args.gemini_api_key or os.getenv("GEMINI_API_KEY"))
    print(json.dumps({"mode":args.mode,"counts":counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
