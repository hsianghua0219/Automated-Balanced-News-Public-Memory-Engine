"""Bounded, source-isolated ingestion helpers. External text is always untrusted."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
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

USER_AGENT = "BalancedNewsPublicMemoryEngine/1.0 (+https://github.com/hsianghua0219/Automated-Balanced-News-Public-Memory-Engine)"


def _https_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.scheme == "https" and bool(parsed.hostname) and not parsed.username and not parsed.password
    except (TypeError, ValueError):
        return False


def decode_google_news_url(url: str) -> str:
    """Decode Google News links; return the input unchanged if not decodable."""
    if not _https_url(url) or "news.google.com" not in (urlparse(url).hostname or ""):
        return url
    try:
        result = gnewsdecoder(url)
        if isinstance(result, dict):
            candidate = result.get("decoded_url") or result.get("url")
            return candidate if isinstance(candidate, str) and _https_url(candidate) else url
    except Exception:
        pass
    return url


def fetch_rss(source: Mapping[str, Any], timeout: int = 8, max_items: int = 100, session: requests.Session | None = None) -> list[dict[str, Any]]:
    """Fetch one configured feed; failures are isolated to the given source."""
    url = source.get("feed_url")
    if not isinstance(url, str) or not _https_url(url):
        return []
    client = session or requests.Session()
    try:
        response = client.get(url, timeout=max(1, min(int(timeout), 30)), headers={"User-Agent": USER_AGENT}, allow_redirects=True)
        response.raise_for_status()
        if not _https_url(response.url):
            return []
        parsed = feedparser.parse(response.content)
    except (requests.RequestException, ValueError):
        return []
    items: list[dict[str, Any]] = []
    for entry in parsed.entries[:max(0, min(int(max_items), 500))]:
        link = str(entry.get("link", ""))
        if not _https_url(link):
            continue
        if (urlparse(link).hostname or "").endswith("news.google.com"):
            link = decode_google_news_url(link)
        published = entry.get("published") or entry.get("updated") or ""
        items.append({
            "source_id": str(source.get("id", "")),
            "publisher": str(source.get("name", "")),
            "title": str(entry.get("title", ""))[:500],
            "url": link,
            "published_at": str(published),
            "summary": BeautifulSoup(str(entry.get("summary", "")), "html.parser").get_text(" ", strip=True)[:5000],
            "content": "",
        })
    return items


def extract_article(url: str, timeout: int = 12, session: requests.Session | None = None) -> str:
    if not _https_url(url):
        return ""
    client = session or requests.Session()
    try:
        response = client.get(url, timeout=max(1, min(int(timeout), 30)), headers={"User-Agent": USER_AGENT}, allow_redirects=True)
        response.raise_for_status()
        if not _https_url(response.url) or len(response.content) > 5_000_000:
            return ""
        text = trafilatura.extract(response.text, include_comments=False, include_tables=False, favor_precision=True)
        return (text or "").strip()[:100_000]
    except (requests.RequestException, ValueError):
        return ""


def burst_density(items: Iterable[Mapping[str, Any]], window_seconds: int = 3600) -> dict[str, Any]:
    """Count independent publisher IDs in a rolling window for each event_id.

    Input must already be reliably clustered. This metric is descriptive only;
    it does not establish truth or independence of syndication chains.
    """
    grouped: dict[str, list[tuple[float, str]]] = {}
    for item in items:
        event_id = str(item.get("event_id") or "")
        published = str(item.get("published_at") or "")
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
        best = 0
        publishers: set[str] = set()
        left = 0
        for right, (stamp, pub) in enumerate(rows):
            while stamp - rows[left][0] > window_seconds:
                left += 1
            distinct = {p for _, p in rows[left:right + 1] if p}
            if len(distinct) > best:
                best, publishers = len(distinct), distinct
        result[event_id] = {"window_seconds": window_seconds, "distinct_publishers": best, "publisher_ids": sorted(publishers)}
    return result


def compress_webp(image_bytes: bytes, max_bytes: int = 25 * 1024, max_dimension: int = 1600) -> bytes:
    """Compress a locally held, authorized image to WebP strictly below limit."""
    if max_bytes <= 0 or len(image_bytes) > 20_000_000:
        raise ValueError("Invalid image limit or oversized input")
    with Image.open(io.BytesIO(image_bytes)) as original:
        image = original.convert("RGB")
        image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
        for quality in (82, 72, 62, 52, 42, 32, 22, 12):
            out = io.BytesIO()
            image.save(out, format="WEBP", quality=quality, method=6, optimize=True)
            data = out.getvalue()
            if len(data) < max_bytes:
                return data
        # Progressively downsample as a final bounded fallback.
        while min(image.size) > 64:
            image = image.resize((max(1, int(image.width * .8)), max(1, int(image.height * .8))), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            image.save(out, format="WEBP", quality=20, method=6)
            if len(out.getvalue()) < max_bytes:
                return out.getvalue()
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
    reader = csv.DictReader(io.StringIO(text))
    return [dict(row) for _, row in zip(range(10_000), reader)]


def content_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
