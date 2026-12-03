#!/usr/bin/env python3
"""Incremental RSS pipeline with persistent dedupe and follow-up triage."""
from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from ai_editor import AIEditor
from builder import build_artifacts
from clusterer import cluster_articles
from entity_and_tracker import (apply_followup_decisions, canonical_url_hash, load_history,
                                parse_utc, record_success, split_new_and_followups)
from fetcher import fetch_rss
from followup_triage import triage_followups
from quota_manager import QuotaManager

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("news_pipeline")
OFFICIAL_KINDS = {"government", "government_health", "government_antifraud", "government_justice", "government_charity_registry"}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_sources(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, list):
        raise ValueError(f"Invalid source configuration: {path}")
    return [source for source in sources if isinstance(source, dict) and source.get("enabled") is not False]


def fetch_items(sources: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for source in sources:
        source_id = str(source.get("id") or "unknown")
        try:
            fetched = fetch_rss(source, timeout=int(source.get("timeout_seconds", 8)), max_items=int(source.get("max_items", 100)))
        except Exception:
            LOG.exception("RSS source failed; skipping source_id=%s", source_id)
            continue
        LOG.info("RSS source_id=%s fetched=%d", source_id, len(fetched))
        for item in fetched:
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            normalized = dict(item)
            normalized.update({"id": url, "event_id": url, "publisher_id": source_id,
                               "source_kind": str(source.get("kind") or "media"),
                               "source_homepage": str(source.get("homepage") or "")})
            items.append(normalized)
    LOG.info("RSS total: enabled_sources=%d fetched_items_with_url=%d", len(list(sources)) if not isinstance(sources, list) else len(sources), len(items))
    return items


def delta_window(history: Mapping[str, Any], now: datetime) -> tuple[datetime, float]:
    """First run defaults to two hours; elapsed window clamps to [0, 6h]."""
    last = parse_utc(history.get("last_successful_run"))
    if last is None:
        return now.astimezone(timezone.utc) - timedelta(hours=2), 2.0
    elapsed = max(0.0, (now.astimezone(timezone.utc) - last).total_seconds() / 3600)
    hours = min(6.0, elapsed)
    return now.astimezone(timezone.utc) - timedelta(hours=hours, minutes=2), hours


def filter_incremental(items: list[dict[str, Any]], history: Mapping[str, Any], lower_bound: datetime, now: datetime) -> list[dict[str, Any]]:
    hashes = history.get("url_hashes", {}) if isinstance(history.get("url_hashes"), dict) else {}
    upper = now.astimezone(timezone.utc) + timedelta(minutes=5)
    kept, expired, duplicate = [], 0, 0
    for item in items:
        published = parse_utc(item.get("published_at"))
        if published is None or published < lower_bound or published > upper:
            expired += 1
            continue
        if canonical_url_hash(str(item.get("url") or "")) in hashes:
            duplicate += 1
            continue
        kept.append(item)
    LOG.info("Delta filter: input=%d kept=%d outside_window_or_undated=%d history_duplicates=%d since=%s",
             len(items), len(kept), expired, duplicate, lower_bound.isoformat())
    return kept


def official_rss_fallback(items: Iterable[Mapping[str, Any]], reason: str) -> list[dict[str, Any]]:
    output = []
    for item in items:
        if item.get("source_kind") not in OFFICIAL_KINDS:
            continue
        url, title = str(item.get("url") or ""), str(item.get("title") or "").strip()
        if not url.startswith("https://") or not title:
            continue
        source_id = str(item.get("id") or url)
        output.append({"status":"publish", "id":source_id, "event_id":source_id,
                       "category":"官方原始公告（未經 AI 編輯）", "headline":title,
                       "summary":str(item.get("summary") or "請查閱官方原文。"),
                       "published_at":item.get("published_at") or "", "timeline":[],
                       "verified_facts":[], "claims_a":[], "claims_b":[],
                       "unknowns":["官方來源原始 RSS；未經 AI 編輯或獨立查證。"],
                       "source_ids":[source_id], "sources":[{"publisher":item.get("publisher","官方來源"),"url":url}],
                       "official_rss_fallback":True,"fallback_reason":reason,"icons":[],"charts":[]})
    return output


def merge_output(bundles: list[dict[str, Any]], stories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {str(bundle.get("event_id") or bundle.get("id")): bundle for bundle in bundles}
    output = []
    for candidate in stories:
        if not isinstance(candidate, dict):
            continue
        story = dict(candidate)
        bundle = lookup.get(str(story.get("event_id") or ""))
        if bundle:
            for key in ("id", "event_id", "published_at", "sources", "source_ids", "publisher_count", "is_viral_breakout"):
                if key in bundle:
                    story.setdefault(key, bundle[key])
            story.setdefault("headline", bundle.get("headline", ""))
        output.append(story)
    return output


def published_source_items(published: Iterable[Mapping[str, Any]], fetched: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Only mark RSS URLs as seen when a published story actually cites them.

    Previously every fetched URL was added to the 14-day dedupe index, including
    items filtered out before AI and batches where AI returned only hold/reject.
    That permanently suppressed those stories on later runs and could leave the
    live feed empty. Keep non-published source URLs eligible for the next window.
    """
    cited_hashes: set[str] = set()
    for story in published:
        for source in story.get("sources", []) if isinstance(story.get("sources"), list) else []:
            if isinstance(source, Mapping) and source.get("url"):
                cited_hashes.add(canonical_url_hash(str(source["url"])))
        for source_id in story.get("source_ids", []) if isinstance(story.get("source_ids"), list) else []:
            if isinstance(source_id, str) and source_id.startswith("https://"):
                cited_hashes.add(canonical_url_hash(source_id))
    return [item for item in fetched
            if str(item.get("url") or "").startswith("https://")
            and canonical_url_hash(str(item["url"])) in cited_hashes]


def run(mode: str, gemini_key: str | None) -> dict[str, int]:
    now = datetime.now(timezone.utc)
    config = ROOT / "config"
    data_dir, docs_data = ROOT / "data", ROOT / "docs" / "data"
    history_path = data_dir / "history_index.json"
    history = load_history(history_path)
    lower_bound, window_hours = delta_window(history, now)
    LOG.info("Incremental fetch window=%.2f hours", window_hours)

    policy_path = config / "quota_policy.json"
    policy = load_json(policy_path) if policy_path.exists() else {}
    quota = QuotaManager(data_dir / "quota_state.json", policy)
    quota.write_status(docs_data / "system_status.json", ROOT)

    sources = load_sources(config / "rss_sources.json")
    all_fetched = fetch_items(sources)
    incremental = filter_incremental(all_fetched, history, lower_bound, now)
    bundles = cluster_articles(incremental)
    LOG.info("Funnel: fetched=%d incremental=%d clusters=%d", len(all_fetched), len(incremental), len(bundles))
    fresh, followup_candidates = split_new_and_followups(bundles, history, now)
    LOG.info("Funnel: new=%d followup_candidates=%d", len(fresh), len(followup_candidates))

    editor: AIEditor | None = None
    stories: list[dict[str, Any]] = []
    fallback_reason = ""
    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key
        if fresh or followup_candidates:
            try:
                editor = AIEditor(str(config / "system_prompt.md"), quota)
                if followup_candidates:
                    decisions = triage_followups(editor, followup_candidates)
                    new_followups = apply_followup_decisions(history, followup_candidates, decisions, now)
                    fresh.extend(new_followups)
                    LOG.info("Follow-up triage: candidates=%d drop=%d append=%d new=%d",
                             len(followup_candidates),
                             sum(x["action"] == "DROP" for x in decisions),
                             sum(x["action"] == "APPEND_UPDATE" for x in decisions),
                             sum(x["action"] == "NEW_FOLLOWUP" for x in decisions))
                if fresh:
                    stories = editor.edit_batch(fresh, str(ROOT))
                status_counts = Counter(str(item.get("status", "missing")) for item in stories if isinstance(item, dict))
                validation_counts = Counter(error for item in stories if isinstance(item, dict)
                                            for error in item.get("programmatic_errors", []) if isinstance(error, str))
                LOG.info("AI funnel: input_events=%d returned=%d statuses=%s validation_errors=%s",
                         len(fresh), len(stories), dict(status_counts), dict(validation_counts))
                if not any(x.get("status") == "publish" for x in stories if isinstance(x, dict)):
                    fallback_reason = "Gemini returned no publishable stories"
            except Exception as exc:
                fallback_reason = f"Gemini failure: {type(exc).__name__}: {exc}"
                LOG.exception("Gemini pipeline failed")
    else:
        fallback_reason = "GEMINI_API_KEY is not configured"
        LOG.warning(fallback_reason)

    merged = merge_output(fresh, stories)
    if fallback_reason and not any(item.get("status") == "publish" for item in merged):
        fallback = official_rss_fallback(incremental, fallback_reason)
        LOG.info("Official RSS fallback candidates=%d", len(fallback))
        merged.extend(fallback)

    atomic_write_json(data_dir / "stories.json", {"generated_at":now.isoformat(),"mode":mode,"items":merged})
    entity_path = config / "politicians.json"
    entities = load_json(entity_path) if entity_path.exists() else {"entities":[]}
    limit_path = config / "edition_limits.json"
    edition_limits = load_json(limit_path) if limit_path.exists() else None
    visible = merged
    if mode == "live" and isinstance(edition_limits, dict) and isinstance(edition_limits.get("live"), int):
        visible = merged[:max(0, edition_limits["live"])]
    counts = build_artifacts(visible, docs_data, now=now, quota_status=quota.status(ROOT).as_dict(),
                             entity_index=entities, edition_limits=edition_limits if isinstance(edition_limits, dict) else None)
    quota.write_status(docs_data / "system_status.json", ROOT)
    published = [item for item in visible if item.get("status") == "publish"]
    cited_items = published_source_items(published, all_fetched)
    LOG.info("Publish funnel: merged=%d visible=%d published=%d cited_rss_urls=%d", len(merged), len(visible), len(published), len(cited_items))
    LOG.info("Artifact outputs: stories=%s live=%s live_items=%d", data_dir / "stories.json", docs_data / "live.json", counts.get("live", 0))
    # Advance source dedupe only for URLs that were actually included in a published story.
    record_success(history_path, history, now, cited_items, published)
    LOG.info("Published artifacts=%s; history index updated", json.dumps(counts, ensure_ascii=False))
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incremental balanced news publishing pipeline")
    parser.add_argument("--mode", choices=["live", "morning", "noon", "evening", "night"], default="live")
    parser.add_argument("--gemini-api-key", default=None)
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    counts = run(args.mode, args.gemini_api_key or os.getenv("GEMINI_API_KEY"))
    print(json.dumps({"mode":args.mode,"counts":counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
