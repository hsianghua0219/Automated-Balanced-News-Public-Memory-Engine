"""Bounded, source-isolated ingestion helpers. External text is always untrusted."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse

import feedparser
import requests
import trafilatura
from bs4 import BeautifulSoup
from googlenewsdecoder import gnewsdecoder
from PIL import Image

LOG = logging.getLogger("news_fetcher")
USER_AGENT = "BalancedNewsPublicMemoryEngine/1.0 (+https://github.com/hsianghua0219/Automated-Balanced-News-Public-Memory-Engine)"


def _https_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.scheme == "https" and bool(parsed.hostname) and not parsed.username and not parsed.password
    except (TypeError, ValueError):
        return False


def decode_google_news_url(url: str) -> str:
    """Decode Google News links; return the input unchanged if not decodable."""
    try:
        host = (urlparse(url).hostname or "").lower()
        if not _https_url(url) or not (host == "news.google.com" or host.endswith(".news.google.com")):
            return url
        result = gnewsdecoder(url)
        if isinstance(result, dict):
            candidate = result.get("decoded_url") or result.get("url")
            return candidate if isinstance(candidate, str) and _https_url(candidate) else url
    except Exception as exc:
        LOG.warning("Google News URL decode failed: %s", exc)
    return url


def fetch_rss(source: Mapping[str, Any], timeout: int = 8, max_items: int = 100, session: requests.Session | None = None) -> list[dict[str, Any]]:
    """Fetch one configured feed; a failure is logged and isolated to that source."""
    url = source.get("feed_url")
    if not isinstance(url, str) or not _https_url(url):
        if source.get("feed_url_template"):
            LOG.info("Skipping keyword-template source until a keyword is supplied: %s", source.get("id"))
        else:
            LOG.warning("Skipping source with missing/invalid HTTPS feed_url: %s", source.get("id"))
        return []
    client = session or requests.Session()
    try:
        response = client.get(url, timeout=max(1, min(int(timeout), 30)), headers={"User-Agent": USER_AGENT}, allow_redirects=True)
        response.raise_for_status()
        if not _https_url(response.url):
            LOG.warning("Rejected non-HTTPS feed redirect for source=%s", source.get("id"))
            return []
        parsed = feedparser.parse(response.content)
        if getattr(parsed, "bozo", False):
            LOG.warning("Feed parse warning source=%s: %s", source.get("id"), getattr(parsed, "bozo_exception", "unknown"))
    except requests.Timeout:
        LOG.warning("RSS timeout source=%s url=%s", source.get("id"), url)
        return []
    except requests.RequestException as exc:
        LOG.warning("RSS request failed source=%s: %s", source.get("id"), exc)
        return []
    except (ValueError, TypeError) as exc:
        LOG.warning("RSS parse failed source=%s: %s", source.get("id"), exc)
        return []

    items: list[dict[str, Any]] = []
    for entry in parsed.entries[:max(0, min(int(max_items), 500))]:
        link = str(entry.get("link", ""))
        if not _https_url(link):
            continue
        if (urlparse(link).hostname or "").lower().endswith("news.google.com"):
            link = decode_google_news_url(link)
        published = entry.get("published") or entry.get("updated") or ""
        summary_html = str(entry.get("summary", ""))
        content_parts = entry.get("content") or []
        if content_parts and isinstance(content_parts, list):
            summary_html = str(content_parts[0].get("value", summary_html))
        items.append({
            "source_id": str(source.get("id", "")),
            "publisher": str(source.get("name", "")),
            "title": BeautifulSoup(str(entry.get("title", "")), "html.parser").get_text(" ", strip=True)[:500],
            "url": link,
            "published_at": str(published),
            "summary": BeautifulSoup(summary_html, "html.parser").get_text(" ", strip=True)[:5000],
            "content": "",
        })
    return items


def extract_article(url: str, timeout: int = 8, session: requests.Session | None = None) -> str:
    """Extract public article text with a bounded request; paywalls/blocks return empty."""
    if not _https_url(url):
        return ""
    client = session or requests.Session()
    try:
        response = client.get(url, timeout=max(1, min(int(timeout), 30)), headers={"User-Agent": USER_AGENT}, allow_redirects=True)
        response.raise_for_status()
        if not _https_url(response.url) or len(response.content) > 5_000_000:
            return ""
        text = trafilatura.extract(response.text, include_comments=False, include_tables=False, favor_precision=True)
        if text:
            return text.strip()[:100_000]
        # Conservative parser fallback; avoid returning navigation and scripts.
        soup = BeautifulSoup(response.text, "html.parser")
        for node in soup(["script", "style", "nav", "footer", "header", "aside"]):
            node.decompose()
        article = soup.find("article") or soup.find("main") or soup.body
        return article.get_text("\n", strip=True)[:100_000] if article else ""
    except requests.Timeout:
        LOG.info("Article extraction timeout; skipping %s", url)
        return ""
    except requests.RequestException as exc:
        LOG.info("Article extraction unavailable (blocked/paywall/network): %s (%s)", url, exc)
        return ""


def burst_density(items: Iterable[Mapping[str, Any]], window_seconds: int = 3600) -> dict[str, Any]:
    """Count distinct source IDs per pre-clustered event in a rolling time window."""
    grouped: dict[str, list[tuple[float, str]]] = {}
    for item in items:
        event_id, published = str(item.get("event_id") or ""), str(item.get("published_at") or "")
        if not event_id or not published:
            continue
        try:
            dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                continue
            grouped.setdefault(event_id, []).append((dt.timestamp(), str(item.get("publisher_id") or item.get("source_id") or "")))
        except ValueError:
            continue
    result: dict[str, Any] = {}
    for event_id, rows in grouped.items():
        rows.sort()
        best, publishers, left = 0, set(), 0
        for right, (stamp, _) in enumerate(rows):
            while left <= right and stamp - rows[left][0] > window_seconds:
                left += 1
            distinct = {publisher for _, publisher in rows[left:right + 1] if publisher}
            if len(distinct) > best:
                best, publishers = len(distinct), distinct
        result[event_id] = {"window_seconds": window_seconds, "distinct_publishers": best, "publisher_ids": sorted(publishers), "breakthrough": best >= 5}
    return result


def compress_webp(image_bytes: bytes, max_bytes: int = 25 * 1024, max_dimension: int = 800) -> bytes:
    """Compress a locally held, authorized image to WebP strictly below limit."""
    if max_bytes <= 0 or len(image_bytes) > 20_000_000:
        raise ValueError("Invalid image limit or oversized input")
    with Image.open(io.BytesIO(image_bytes)) as original:
        image = original.convert("RGB")
        image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
        while True:
            for quality in (82, 72, 62, 52, 42, 32, 22, 12):
                out = io.BytesIO()
                image.save(out, format="WEBP", quality=quality, method=6, optimize=True)
                if len(out.getvalue()) < max_bytes:
                    return out.getvalue()
            if image.width <= 64 or image.height <= 64:
                break
            image = image.resize((max(1, int(image.width * .8)), max(1, int(image.height * .8))), Image.Resampling.LANCZOS)
    raise ValueError("Image cannot be encoded below configured size")


def read_sheets_csv(url: str, timeout: int = 15, max_bytes: int = 2_000_000, session: requests.Session | None = None) -> list[dict[str, str]]:
    """Read an explicitly supplied HTTPS CSV export (e.g. published Sheets CSV)."""
    if not _https_url(url):
        raise ValueError("CSV URL must use HTTPS and contain no userinfo")
    client = session or requests.Session()
    response = client.get(url, timeout=max(1, min(int(timeout), 30)), headers={"User-Agent": USER_AGENT}, allow_redirects=True, stream=True)
    response.raise_for_status()
    if not _https_url(response.url):
        raise ValueError("Refusing non-HTTPS redirect")
    chunks, total = [], 0
    for chunk in response.iter_content(16_384):
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("CSV exceeds size limit")
        chunks.append(chunk)
    text = b"".join(chunks).decode("utf-8-sig", errors="replace")
    return [dict(row) for _, row in zip(range(10_000), csv.DictReader(io.StringIO(text)))]


def content_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
