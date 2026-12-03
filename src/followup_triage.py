"""Title-only follow-up triage: no RSS summaries or article bodies are sent."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Mapping, Sequence

LOG = logging.getLogger("news_followup_triage")


def _clean(value: Any, limit: int) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", " ", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def triage_followups(editor: Any, candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Classify title-only follow-up candidates, with Search grounding enabled."""
    if not candidates:
        return []
    rows = []
    seen_event_ids: set[str] = set()
    for item in candidates:
        bundle, prior = item.get("bundle", {}), item.get("prior", {})
        event_id = _clean(bundle.get("event_id") or bundle.get("id") or "", 160)
        if not event_id or event_id in seen_event_ids:
            continue
        seen_event_ids.add(event_id)
        rows.append({
            "event_id": event_id,
            "prior_event_id": _clean(prior.get("event_id"), 160),
            "new_title": _clean(bundle.get("headline") or bundle.get("title"), 300),
            "prior_title": _clean(prior.get("headline") or prior.get("title"), 300),
        })
    if not rows:
        return []
    prompt = (
        "只提供下列新舊新聞標題與事件識別碼，不提供任何新聞正文。"
        "請使用 Google Search 核對是否存在可由公開來源支持的實質新進展。"
        "每項只可選 DROP、APPEND_UPDATE 或 NEW_FOLLOWUP；不得依模型記憶推定。"
        "只回傳 JSON object："
        "{\"decisions\":[{\"event_id\":\"輸入 id\","
        "\"action\":\"DROP|APPEND_UPDATE|NEW_FOLLOWUP\",\"summary\":\"不超過一句\","
        "\"source_urls\":[\"本次搜尋驗證的 HTTPS URL\"]}]}。\n"
        "INPUT_TITLE_PAIRS=" + json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    )
    try:
        result = editor._call(prompt, search=True)
        decisions = result.get("decisions")
        if not isinstance(decisions, list):
            raise ValueError("triage response missing decisions list")
        allowed = {str(row["event_id"]) for row in rows}
        grounding_urls = set(result.get("_grounding_urls", []))
        by_id: dict[str, dict[str, Any]] = {}
        for decision in decisions:
            if not isinstance(decision, dict):
                continue
            event_id = str(decision.get("event_id") or "")
            if event_id not in allowed:
                continue
            action = str(decision.get("action", "DROP")).upper()
            if action not in {"DROP", "APPEND_UPDATE", "NEW_FOLLOWUP"}:
                action = "DROP"
            urls = decision.get("source_urls", [])
            if not isinstance(urls, list):
                urls = []
            urls = [url for url in urls if isinstance(url, str) and url in grounding_urls]
            by_id[event_id] = {"event_id": event_id, "action": action,
                               "summary": _clean(decision.get("summary"), 500),
                               "source_urls": urls}
        return [by_id.get(str(row["event_id"]), {"event_id": str(row["event_id"]),
                                                   "action": "DROP", "summary": "", "source_urls": []})
                for row in rows]
    except Exception:
        LOG.exception("Follow-up triage failed; dropping candidates to avoid duplicate publication")
        return [{"event_id": str(row["event_id"]), "action": "DROP", "summary": "", "source_urls": []}
                for row in rows]
