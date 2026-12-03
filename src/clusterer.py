"""Deterministic lightweight title/time/URL event index; no article bodies."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping

WORD_RE = re.compile(r"[\w\u3400-\u9fff]+", re.UNICODE)
SPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[\W_]+", re.UNICODE)
OFFICIAL_KINDS = {"government", "government_health", "government_antifraud", "government_justice", "government_charity_registry"}
URGENT_TERMS = ("快訊", "突發", "地震", "颱風", "重大事故", "警報", "165", "反詐", "災害")


def _timestamp(item: Mapping[str, Any]) -> datetime | None:
    raw = item.get("published_at")
    if not raw:
        return None
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _normalize(text: str) -> str:
    return SPACE_RE.sub(" ", PUNCT_RE.sub(" ", str(text or "").casefold())).strip()


def chinese_ngrams(text: str, n: int = 2) -> set[str]:
    compact = _normalize(text).replace(" ", "")
    cjk_runs = re.findall(r"[\u3400-\u9fff]+", compact)
    grams = {run[i:i+n] for run in cjk_runs for i in range(max(0, len(run) - n + 1))}
    words = WORD_RE.findall(_normalize(text))
    grams.update(" ".join(words[i:i+2]) for i in range(max(0, len(words) - 1)))
    return grams


def _similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    lt, rt = _normalize(str(left.get("title", ""))), _normalize(str(right.get("title", "")))
    sequence = SequenceMatcher(None, lt, rt, autojunk=False).ratio() if lt and rt else 0.0
    lgrams, rgrams = chinese_ngrams(lt), chinese_ngrams(rt)
    overlap = len(lgrams & rgrams) / max(1, len(lgrams | rgrams))
    return 0.65 * sequence + 0.35 * overlap


def _publisher(item: Mapping[str, Any]) -> str:
    return str(item.get("publisher_id") or item.get("publisher") or item.get("source_id") or "unknown").strip().casefold()


def _viral(items: list[Mapping[str, Any]], window_hours: int = 3, threshold: int = 5) -> tuple[bool, int]:
    dated = sorted((stamp, _publisher(item)) for item in items if (stamp := _timestamp(item)) is not None)
    best = 0
    for right, (stamp, _) in enumerate(dated):
        left = right
        while left > 0 and (stamp - dated[left - 1][0]).total_seconds() <= window_hours * 3600:
            left -= 1
        best = max(best, len({publisher for _, publisher in dated[left:right + 1] if publisher}))
    return best >= threshold, best


def cluster_articles(items: Iterable[Mapping[str, Any]], *, threshold: float = 0.57, window_hours: int = 6) -> list[dict[str, Any]]:
    """Group RSS headlines and retain only compact timeline/source indexes."""
    articles = []
    for raw in items:
        title = str(raw.get("title") or "").strip()
        url = str(raw.get("url") or "").strip()
        if not title or not url:
            continue
        # Explicitly discard RSS summary/content fields even if a caller provides them.
        articles.append({key: raw.get(key, "") for key in (
            "id", "title", "url", "published_at", "source_id", "publisher", "publisher_id", "source_kind"
        )})
    articles.sort(key=lambda item: (_timestamp(item) or datetime.min.replace(tzinfo=timezone.utc), str(item.get("url", ""))), reverse=True)
    groups: list[list[dict[str, Any]]] = []
    max_span = window_hours * 3600
    for article in articles:
        article_time = _timestamp(article)
        best_index, best_score = None, 0.0
        for index, group in enumerate(groups):
            dated = [stamp for member in group if (stamp := _timestamp(member)) is not None]
            if article_time and dated and min(abs((article_time - stamp).total_seconds()) for stamp in dated) > max_span:
                continue
            score = max((_similarity(article, member) for member in group[:8]), default=0.0)
            if score >= threshold and score > best_score:
                best_index, best_score = index, score
        if best_index is None:
            groups.append([article])
        else:
            groups[best_index].append(article)

    result: list[dict[str, Any]] = []
    for group in groups:
        urls = sorted(str(item.get("url") or "") for item in group)
        event_id = "event-" + hashlib.sha1("\n".join(urls).encode("utf-8")).hexdigest()[:16]
        pubs = sorted({_publisher(item) for item in group if _publisher(item)})
        viral, count_3h = _viral(group)
        times = [_timestamp(item) for item in group]
        times = [stamp for stamp in times if stamp is not None]
        sources = [{"publisher": str(item.get("publisher") or item.get("source_id") or "來源"),
                    "title": str(item.get("title") or "")[:240], "url": str(item.get("url") or ""),
                    "published_at": str(item.get("published_at") or ""),
                    "source_id": str(item.get("id") or item.get("url") or "")}
                   for item in group]
        timeline = [{"published_at": source["published_at"], "title": source["title"],
                     "url": source["url"], "publisher": source["publisher"]}
                    for source in sorted(sources, key=lambda x: x["published_at"])]
        text = " ".join(source["title"] for source in sources).casefold()
        result.append({
            "id": event_id, "event_id": event_id,
            "headline": str(group[0].get("title") or "")[:240],
            "title": str(group[0].get("title") or "")[:240],
            "published_at": min(times).isoformat() if times else "",
            "timeline": timeline, "sources": sources,
            "source_ids": [source["source_id"] for source in sources],
            "publisher_count": len(pubs), "publisher_ids": pubs,
            "is_viral_breakout": viral, "publishers_in_3h": count_3h,
            "has_official_source": any(str(item.get("source_kind") or "") in OFFICIAL_KINDS for item in group),
            "is_urgent": any(term.casefold() in text for term in URGENT_TERMS),
        })
    return sorted(result, key=lambda bundle: (
        bool(bundle["is_viral_breakout"]), bool(bundle["is_urgent"]),
        bool(bundle["has_official_source"]), int(bundle["publisher_count"]),
    ), reverse=True)
