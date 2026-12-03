"""Persistent URL deduplication and recent-event history helpers."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping


def canonical_url_hash(url: str) -> str:
    """Hash the normalized URL without storing private tracking parameters in the index."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
    parts = urlsplit(str(url).strip())
    host = (parts.hostname or "").lower()
    path = re.sub(r"/+$", "", parts.path) or "/"
    query = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
             if not key.lower().startswith("utm_") and key.lower() not in {"fbclid", "gclid", "ref", "source"}]
    canonical = urlunsplit((parts.scheme.lower(), host, path, urlencode(sorted(query)), ""))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_utc(value: Any) -> datetime | None:
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def load_history(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("url_hashes", {})
            data.setdefault("published_events", [])
            data.setdefault("last_successful_run", None)
            return data
    except (OSError, ValueError):
        pass
    return {"version": 1, "last_successful_run": None, "url_hashes": {}, "published_events": [], "follow_up_candidates": []}


def save_history(path: str | Path, history: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".history-", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(history, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _text_similarity(left: str, right: str) -> float:
    normalize = lambda text: re.sub(r"[^\w\u3400-\u9fff]", "", str(text or "").casefold())
    a, b = normalize(left), normalize(right)
    if not a or not b:
        return 0.0
    sequence = SequenceMatcher(None, a, b, autojunk=False).ratio()
    bigrams_a = {a[i:i+2] for i in range(len(a)-1)}
    bigrams_b = {b[i:i+2] for i in range(len(b)-1)}
    overlap = len(bigrams_a & bigrams_b) / max(1, len(bigrams_a | bigrams_b))
    return max(sequence, overlap)


def split_new_and_followups(bundles: list[dict[str, Any]], history: Mapping[str, Any], now: datetime,
                            threshold: float = 0.62) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cutoff = now.astimezone(timezone.utc) - timedelta(days=14)
    recent = [item for item in history.get("published_events", []) if isinstance(item, dict)
              and (parse_utc(item.get("published_at")) or datetime.min.replace(tzinfo=timezone.utc)) >= cutoff]
    new_events, followups = [], []
    for bundle in bundles:
        title = str(bundle.get("headline") or bundle.get("title") or "")
        best, score = None, 0.0
        for old in recent:
            old_title = str(old.get("headline") or old.get("title") or "")
            similarity = _text_similarity(title, old_title)
            old_entities = {str(x).casefold() for x in old.get("entities", []) if x}
            new_entities = {str(x).casefold() for x in bundle.get("entities", []) if x}
            if old_entities and new_entities:
                overlap = len(old_entities & new_entities) / max(1, len(old_entities | new_entities))
                similarity = max(similarity, 0.7 * similarity + 0.3 * overlap)
            if similarity > score:
                best, score = old, similarity
        if best and score >= threshold:
            followups.append({"bundle": bundle, "prior": best, "similarity": round(score, 3)})
        else:
            new_events.append(bundle)
    return new_events, followups


def record_success(path: str | Path, history: dict[str, Any], now: datetime,
                   fetched_items: list[Mapping[str, Any]], published: list[Mapping[str, Any]],
                   updates: list[Mapping[str, Any]] | None = None) -> None:
    """Record URL hashes and public events only after artifacts were written successfully."""
    expiry = now.astimezone(timezone.utc) - timedelta(days=14)
    hashes = history.get("url_hashes") if isinstance(history.get("url_hashes"), dict) else {}
    for item in fetched_items:
        url = str(item.get("url") or "")
        published_at = parse_utc(item.get("published_at"))
        if url and published_at and published_at >= expiry:
            hashes[canonical_url_hash(url)] = published_at.isoformat()
    history["url_hashes"] = {key: value for key, value in hashes.items()
                              if (parse_utc(value) or datetime.min.replace(tzinfo=timezone.utc)) >= expiry}
    events = [item for item in history.get("published_events", []) if isinstance(item, dict)
              and (parse_utc(item.get("published_at")) or datetime.min.replace(tzinfo=timezone.utc)) >= expiry]
    known = {str(item.get("event_id")) for item in events}
    for story in published:
        event_id = str(story.get("event_id") or story.get("id") or "")
        if not event_id:
            continue
        record = {"event_id": event_id, "headline": story.get("headline", ""),
                  "published_at": story.get("published_at") or now.isoformat(),
                  "summary": str(story.get("summary") or "")[:300],
                  "entities": story.get("entities", []) if isinstance(story.get("entities"), list) else [],
                  "follow_ups": story.get("follow_ups", [])}
        if event_id in known:
            events = [record if str(old.get("event_id")) == event_id else old for old in events]
        else:
            events.append(record)
            known.add(event_id)
    history["published_events"] = events[-2000:]
    history.setdefault("follow_up_candidates", [])
    history["last_successful_run"] = now.astimezone(timezone.utc).isoformat()
    history["version"] = 1
    save_history(path, history)


def apply_followup_decisions(history: dict[str, Any], candidates: list[dict[str, Any]], decisions: list[dict[str, Any]], now: datetime) -> list[dict[str, Any]]:
    """Persist triage metadata; NEW_FOLLOWUP returns candidate for separate publication."""
    by_id = {str(item.get("event_id")): item for item in history.get("published_events", []) if isinstance(item, dict)}
    publish_new = []
    for candidate, decision in zip(candidates, decisions):
        prior = candidate.get("prior", {})
        bundle = candidate.get("bundle", {})
        old = by_id.get(str(prior.get("event_id")))
        action = str(decision.get("action", "DROP")).upper()
        if action not in {"DROP", "APPEND_UPDATE", "NEW_FOLLOWUP"}:
            action = "DROP"
        if action == "APPEND_UPDATE" and old:
            updates = old.setdefault("follow_up_updates", [])
            updates.append({"at": now.astimezone(timezone.utc).isoformat(),
                           "summary": str(decision.get("summary") or "")[:500],
                           "sources": bundle.get("sources", [])[:5]})
            continue
        if action == "NEW_FOLLOWUP":
            follow = dict(bundle)
            follow["context_from_event_id"] = str(prior.get("event_id") or "")
            follow["follow_ups"] = [{"event_id": str(prior.get("event_id") or ""), "direction": "older", "relation": "follow_up"}]
            follow["followup_summary"] = str(decision.get("summary") or "")[:500]
            if old:
                links = old.setdefault("follow_ups", [])
                if not any(str(link.get("event_id")) == str(follow.get("event_id")) for link in links):
                    links.append({"event_id": str(follow.get("event_id") or ""), "direction": "newer", "relation": "follow_up"})
            publish_new.append(follow)
    return publish_new
