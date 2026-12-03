"""Deterministic local pre-clustering for RSS stories; no model/API calls."""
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
    text = PUNCT_RE.sub(" ", str(text or "").casefold())
    return SPACE_RE.sub(" ", text).strip()


def chinese_ngrams(text: str, n: int = 2) -> set[str]:
    """Return character bigrams from compact CJK runs and token bigrams otherwise."""
    compact = _normalize(text).replace(" ", "")
    cjk = re.findall(r"[\u3400-\u9fff]+", compact)
    grams = {run[i:i+n] for run in cjk for i in range(max(0, len(run) - n + 1))}
    words = WORD_RE.findall(_normalize(text))
    grams.update(" ".join(words[i:i+2]) for i in range(max(0, len(words) - 1)))
    return grams


def _similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    lt = _normalize(str(left.get("title", "")))
    rt = _normalize(str(right.get("title", "")))
    title_seq = SequenceMatcher(None, lt, rt, autojunk=False).ratio() if lt and rt else 0.0
    lgrams = chinese_ngrams(lt + " " + str(left.get("summary", "")))
    rgrams = chinese_ngrams(rt + " " + str(right.get("summary", "")))
    overlap = len(lgrams & rgrams) / max(1, len(lgrams | rgrams))
    title_grams_l, title_grams_r = chinese_ngrams(lt), chinese_ngrams(rt)
    title_overlap = len(title_grams_l & title_grams_r) / max(1, len(title_grams_l | title_grams_r))
    return max(0.58 * title_seq + 0.42 * overlap, 0.72 * title_overlap + 0.28 * title_seq)


def _publisher(item: Mapping[str, Any]) -> str:
    value = str(item.get("publisher_id") or item.get("publisher") or item.get("source_id") or "unknown").strip().casefold()
    # Multiple category feeds from the same outlet count as one media organization.
    normalized = re.sub(r"[\s_\-]*(政治|社會|社会|生活|產經|产经|國際|国际|要聞|要闻|資安|科技|新聞|新闻|快訊|快讯)$", "", value)
    aliases = {
        "中央社": "中央通訊社", "cna": "中央通訊社", "公視": "公視新聞網", "pts": "公視新聞網",
        "自由時報": "自由時報", "ltn": "自由時報", "聯合新聞網": "聯合報", "udn": "聯合報",
        "newtalk": "新頭殼", "新頭殼 newtalk": "新頭殼", "ithome": "ithome",
    }
    return aliases.get(normalized, normalized)


def _viral(items: list[Mapping[str, Any]], window_hours: int = 3, threshold: int = 5) -> tuple[bool, int]:
    dated = sorted((stamp, _publisher(item)) for item in items if (stamp := _timestamp(item)) is not None)
    left = 0
    best = 0
    for right, (stamp, _) in enumerate(dated):
        while left <= right and (stamp - dated[left][0]).total_seconds() > window_hours * 3600:
            left += 1
        count = len({publisher for _, publisher in dated[left:right+1] if publisher})
        best = max(best, count)
    # With missing timestamps, do not claim a time-bounded breakout.
    return best >= threshold, best


def cluster_articles(items: Iterable[Mapping[str, Any]], *, threshold: float = 0.57, window_hours: int = 6) -> list[dict[str, Any]]:
    """Greedily group similar RSS items within a bounded time span.

    This is a candidate clustering heuristic, not evidence that reports are
    independent or factually equivalent. Every original source is retained.
    """
    articles = [dict(item) for item in items if str(item.get("title") or "").strip()]
    articles.sort(key=lambda item: (_timestamp(item) or datetime.min.replace(tzinfo=timezone.utc), str(item.get("id") or item.get("url") or "")), reverse=True)
    bundles: list[list[dict[str, Any]]] = []
    max_span = window_hours * 3600
    for article in articles:
        article_time = _timestamp(article)
        best_index, best_score = None, 0.0
        for index, group in enumerate(bundles):
            dated = [_timestamp(member) for member in group]
            dated = [value for value in dated if value]
            if article_time and dated and min(abs((article_time - value).total_seconds()) for value in dated) > max_span:
                continue
            score = max((_similarity(article, member) for member in group[:6]), default=0.0)
            if score >= threshold and score > best_score:
                best_index, best_score = index, score
        if best_index is None:
            bundles.append([article])
        else:
            bundles[best_index].append(article)

    result: list[dict[str, Any]] = []
    for group in bundles:
        urls = sorted(str(item.get("url") or item.get("id") or "") for item in group)
        digest = hashlib.sha1("\n".join(urls).encode("utf-8")).hexdigest()[:16]
        pubs = sorted({_publisher(item) for item in group if _publisher(item)})
        viral, count_3h = _viral(group)
        kinds = {str(item.get("source_kind") or "") for item in group}
        official = any(kind in OFFICIAL_KINDS for kind in kinds)
        text = " ".join(f"{item.get('title', '')} {item.get('summary', '')}" for item in group)
        urgent = any(term.casefold() in text.casefold() for term in URGENT_TERMS)
        published_values = [_timestamp(item) for item in group]
        published_values = [value for value in published_values if value]
        result.append({
            "id": f"event-{digest}", "event_id": f"event-{digest}",
            "headline": str(group[0].get("title") or ""),
            "title": str(group[0].get("title") or ""),
            "summary": str(group[0].get("summary") or ""),
            "published_at": min(published_values).isoformat() if published_values else "",
            "articles": group,
            "source_ids": [str(item.get("id") or item.get("url") or "") for item in group],
            "sources": [{"publisher": item.get("publisher", "來源"), "url": item.get("url", ""), "published_at": item.get("published_at", ""), "source_id": item.get("id", "")} for item in group],
            "publisher_count": len(pubs), "publisher_ids": pubs,
            "is_viral_breakout": viral, "publishers_in_3h": count_3h,
            "has_official_source": official, "is_urgent": urgent,
        })
    return sorted(result, key=lambda bundle: (
        bool(bundle["is_viral_breakout"]), bool(bundle["is_urgent"]),
        bool(bundle["has_official_source"]), int(bundle["publisher_count"]),
    ), reverse=True)
