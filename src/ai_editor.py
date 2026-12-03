"""Evidence-constrained Gemini editing with title-only Google Search grounding."""
from __future__ import annotations

import json
import logging
import os
import re
import time
import tempfile
from collections import Counter
from typing import Any, Mapping, Sequence

from google import genai
from google.genai import types

LOG = logging.getLogger("news_ai_editor")
ALLOWED_STATUSES = {"publish", "hold", "reject"}
ALLOWED_ICONS = {"GAVEL", "ALERT", "VIRUS", "HEART_HAND", "CHART", "QUOTE", "VERIFY", "VERIFIED"}
ALLOWED_CHART_TYPES = {"bar", "line", "pie", "table"}
EMOJI_RE = re.compile("[\\U0001F000-\\U0001FAFF\\u2600-\\u27BF]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|[\ud800-\udfff]")
FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
API_KEY_RE = re.compile(r"(?i)(AIza[0-9A-Za-z_-]{20,}|(?:api[_ -]?key|key)\s*[:=]\s*)[^\s,;}]+")
JSON_ONLY = "CRITICAL: Output ONLY a valid raw JSON object/array. Do NOT include markdown, greetings, explanations, inline data, or text outside the JSON structure."
NON_TEXT_MODEL_TERMS = ("embedding", "image", "imagen", "tts", "text-to-speech", "live", "transcribe", "transcription", "aqa", "audio", "video", "veo", "robotics")


class GeminiProtocolError(ValueError):
    pass


def clean_text(value: Any, limit: int | None = None) -> str:
    text = CONTROL_RE.sub(" ", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] if limit is not None else text


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    return API_KEY_RE.sub("[REDACTED_API_KEY]", clean_text(message, 3000))


def build_untrusted_xml(items: Sequence[Mapping[str, Any]]) -> str:
    """Backward-compatible name: sends only event IDs and titles, never article text."""
    payload = []
    seen = set()
    for index, item in enumerate(items):
        title = clean_text(item.get("headline") or item.get("title"), 300)
        if not title:
            continue
        event_id = clean_text(item.get("event_id") or item.get("id") or f"event-{index+1}", 160)
        key = event_id, title.casefold()
        if key in seen:
            continue
        seen.add(key)
        payload.append({"event_id": event_id, "title": title})
    return json.dumps({"title_batch": payload}, ensure_ascii=False)


def _extract_json_value(text: str) -> Any:
    cleaned = FENCE_RE.sub("", text or "").strip()
    start = next((i for i, char in enumerate(cleaned) if char in "{["), None)
    if start is None:
        raise GeminiProtocolError("No JSON object or array in Gemini text")
    opening = cleaned[start]
    closing = "}" if opening == "{" else "]"
    depth, quoted, escaped = 0, False, False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                candidate = cleaned[start:index+1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError as exc:
                    raise GeminiProtocolError("Gemini returned invalid JSON") from exc
    raise GeminiProtocolError("Gemini JSON is truncated or incomplete")


def _grounding_urls(response: Any) -> list[str]:
    urls: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        metadata = getattr(candidate, "grounding_metadata", None)
        chunks = getattr(metadata, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            uri = getattr(web, "uri", None)
            if isinstance(uri, str) and uri.startswith("https://"):
                urls.append(uri)
    return sorted(set(urls))


def _response_text(response: Any) -> tuple[str, dict[str, Any]]:
    text_parts: list[str] = []
    part_types: set[str] = set()
    finish_reasons: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        finish_reasons.append(str(getattr(candidate, "finish_reason", "unknown") or "unknown"))
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text.strip():
                text_parts.append(text)
                part_types.add("text")
            if getattr(part, "inline_data", None) is not None:
                part_types.add("inline_data")
    if not text_parts:
        fallback = getattr(response, "text", None)
        if isinstance(fallback, str) and fallback.strip():
            text_parts.append(fallback)
            part_types.add("text")
    text = "\n".join(text_parts).strip()
    return text, {"candidate_count": len(candidates), "finish_reasons": finish_reasons,
                  "part_types": sorted(part_types), "text_length": len(text)}


def _json_from_response(response: Any) -> dict[str, Any]:
    text, metadata = _response_text(response)
    LOG.info("Gemini response metadata=%s", json.dumps(metadata, ensure_ascii=True))
    if not text:
        raise GeminiProtocolError("Gemini returned no text; " + json.dumps(metadata, ensure_ascii=True))
    try:
        parsed = _extract_json_value(text)
    except GeminiProtocolError:
        LOG.warning("Gemini JSON parse failed; response_excerpt=%r", clean_text(text, 200))
        raise
    if not isinstance(parsed, dict):
        raise GeminiProtocolError("Gemini JSON root must be an object")
    parsed["_grounding_urls"] = _grounding_urls(response)
    return parsed


def _model_name(model: Any) -> str:
    return str(getattr(model, "name", "") or "").removeprefix("models/")


def _model_text(model: Any) -> str:
    return " ".join(str(getattr(model, attr, "") or "") for attr in ("name", "display_name", "description")).casefold()


def _supports_generate(model: Any) -> bool:
    methods = getattr(model, "supported_generation_methods", None)
    if methods is None:
        methods = getattr(model, "supported_actions", None)
    return bool(methods) and any(str(method).replace("_", "").casefold() == "generatecontent" for method in methods)


def discover_text_models(client: Any, exclude: set[str] | None = None) -> list[str]:
    excluded = set(exclude or set())
    listed = list(client.models.list())
    eligible = []
    for model in listed:
        name = _model_name(model)
        if not name or name in excluded or not _supports_generate(model):
            continue
        if any(term in _model_text(model) for term in NON_TEXT_MODEL_TERMS):
            continue
        eligible.append(model)
    def rank(model: Any) -> tuple[int, int, int, str]:
        name = _model_name(model).casefold()
        major = tuple(int(part) for part in re.findall(r"gemini-(\d+)(?:\.(\d+))?", name)[0]) if re.findall(r"gemini-(\d+)(?:\.(\d+))?", name) else (0, 0)
        stable = 1 if "preview" not in name and "exp" not in name else 0
        flash = 1 if "flash" in name else 0
        lite = 1 if "lite" in name else 0
        return flash, stable, lite, name
    eligible.sort(key=rank, reverse=True)
    names = [_model_name(model) for model in eligible]
    LOG.info("Gemini text model candidates listed=%d eligible=%d", len(listed), len(names))
    return names


def probe_text_model(client: Any, model_name: str) -> bool:
    try:
        response = client.models.generate_content(
            model=model_name,
            contents='Reply with exactly this JSON object: {"probe":"OK"}',
            config=types.GenerateContentConfig(response_mime_type="application/json", response_modalities=["TEXT"],
                                               max_output_tokens=16, temperature=0),
        )
        text, metadata = _response_text(response)
        try:
            parsed = _extract_json_value(text)
            ok = isinstance(parsed, dict) and parsed.get("probe") == "OK"
        except GeminiProtocolError:
            ok = False
        LOG.info("Gemini model probe model=%s ok=%s metadata=%s", model_name, ok, json.dumps(metadata, ensure_ascii=True))
        return ok
    except Exception as exc:
        LOG.warning("Gemini model probe failed model=%s error=%s", model_name, _safe_error(exc))
        return False


def validate_chart(chart: Any, source_ids: set[str]) -> bool:
    if not isinstance(chart, dict) or chart.get("type") not in ALLOWED_CHART_TYPES:
        return False
    if set(chart) - {"type", "title", "unit", "labels", "values", "source_ids"}:
        return False
    labels, values, sources = chart.get("labels"), chart.get("values"), chart.get("source_ids")
    if not isinstance(labels, list) or not isinstance(values, list) or len(labels) != len(values) or len(labels) > 50:
        return False
    if not isinstance(sources, list) or not sources or not set(sources).issubset(source_ids):
        return False
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
        return False
    return all(isinstance(label, str) and len(label) <= 100 for label in labels)


def validate_story(story: dict[str, Any], source_ids: set[str], grounding_urls: set[str]) -> list[str]:
    errors: list[str] = []
    required = {"status", "event_id", "category", "headline", "timeline", "summary", "verified_facts", "claims_a", "claims_b", "unknowns", "source_ids", "corrections", "icons", "charts", "source_urls"}
    if not required.issubset(story):
        errors.append("missing_required_fields")
    if story.get("status") not in ALLOWED_STATUSES:
        errors.append("invalid_status")
    refs = story.get("source_ids")
    if not isinstance(refs, list) or not set(refs).issubset(source_ids):
        errors.append("unknown_source_id")
    urls = story.get("source_urls")
    if not isinstance(urls, list) or any(not isinstance(url, str) or url not in grounding_urls for url in urls):
        errors.append("unverified_source_url")
    if story.get("status") == "publish" and not urls:
        errors.append("publish_requires_grounding_source")
    if story.get("status") == "publish" and story.get("claims_a") and not story.get("claims_b"):
        story["claims_b"] = ["目前尚未取得當事人公開回應（保留平衡欄位）"]
        story["one_sided_warning"] = True
    for field in ("headline", "summary"):
        if not isinstance(story.get(field), str) or not story[field].strip():
            errors.append(f"invalid_{field}")
    if EMOJI_RE.search(json.dumps(story, ensure_ascii=False)):
        errors.append("emoji_forbidden")
    icons = story.get("icons", [])
    if not isinstance(icons, list) or any(icon not in ALLOWED_ICONS for icon in icons):
        errors.append("invalid_icon")
    charts = story.get("charts", [])
    if not isinstance(charts, list) or any(not validate_chart(chart, source_ids) for chart in charts):
        errors.append("invalid_chart")
    if any(isinstance(story.get(field), str) and ("<svg" in story[field].lower() or "<script" in story[field].lower()) for field in ("headline", "summary")):
        errors.append("unsafe_markup")
    return sorted(set(errors))


class AIEditor:
    def __init__(self, system_prompt_path: str, quota_manager: Any, model: str | None = None, client: Any = None,
                 *, request_interval_seconds: float = 8.0, retry_delay_seconds: float = 20.0,
                 max_retries: int = 2, probe_models: bool = True):
        self.system_prompt = clean_text(open(system_prompt_path, encoding="utf-8").read())
        self.quota = quota_manager
        api_key = os.getenv("GEMINI_API_KEY")
        if client is None and not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.client = client or genai.Client(api_key=api_key)
        self.request_interval_seconds = max(0.0, request_interval_seconds)
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)
        self.max_retries = max(0, min(int(max_retries), 3))
        self.probe_models = probe_models
        self._last_request_at: float | None = None
        self._unavailable_this_run: set[str] = set()
        self._models = discover_text_models(self.client)
        if model:
            model = model.removeprefix("models/")
            if model in self._models:
                self._models.remove(model)
                self._models.insert(0, model)
        if not self._models:
            raise RuntimeError("No eligible text-generation Gemini model was found")
        self.model = self._models[0]
        if probe_models:
            for candidate in self._models:
                if probe_text_model(self.client, candidate):
                    self.model = candidate
                    break
                self._unavailable_this_run.add(candidate)
            else:
                raise RuntimeError("No listed Gemini text model passed the startup text probe")
        LOG.info("Gemini primary model selected=%s candidate_count=%d", self.model, len(self._models))

    @staticmethod
    def _status_code(exc: Exception) -> int | None:
        for value in (getattr(exc, "code", None), getattr(exc, "status_code", None), getattr(getattr(exc, "response", None), "status_code", None)):
            try:
                if value is not None:
                    return int(value)
            except (TypeError, ValueError):
                pass
        match = re.search(r"\b(503|429|404)\b", str(exc))
        return int(match.group(1)) if match else None

    def _switch_model(self, failed_model: str) -> str | None:
        self._unavailable_this_run.add(failed_model)
        for candidate in self._models:
            if candidate in self._unavailable_this_run:
                continue
            if self.probe_models and not probe_text_model(self.client, candidate):
                self._unavailable_this_run.add(candidate)
                continue
            self.model = candidate
            LOG.warning("Gemini model failover %s -> %s", failed_model, candidate)
            return candidate
        return None

    def _pace(self) -> None:
        if self._last_request_at is not None:
            remaining = self.request_interval_seconds - (time.monotonic() - self._last_request_at)
            if remaining > 0:
                time.sleep(remaining)

    def _generate(self, prompt: str, search: bool) -> dict[str, Any]:
        tools = [types.Tool(google_search=types.GoogleSearch())] if search else None
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", response_modalities=["TEXT"],
                                               max_output_tokens=8192, temperature=0.2, tools=tools),
        )
        return _json_from_response(response)

    def _call(self, prompt: str, search: bool = True) -> dict[str, Any]:
        prompt = JSON_ONLY + "\n\n" + clean_text(prompt) + "\n\n" + JSON_ONLY
        attempts: Counter[str] = Counter()
        while True:
            model = self.model
            self._pace()
            self._last_request_at = time.monotonic()
            try:
                result = self._generate(prompt, search)
                self.quota.record_ai_call()
                return result
            except GeminiProtocolError:
                raise
            except Exception as exc:
                code = self._status_code(exc)
                LOG.error("Gemini request failed model=%s status=%s error=%s", model, code, _safe_error(exc))
                if code == 503 and attempts[model] < self.max_retries:
                    attempts[model] += 1
                    time.sleep(self.retry_delay_seconds)
                    continue
                if code == 503:
                    if self._switch_model(model) is not None:
                        continue
                raise

    def edit_batch(self, items: Sequence[Mapping[str, Any]], quota_root: str = ".") -> list[dict[str, Any]]:
        if not items:
            return []
        status = self.quota.status(quota_root)
        if status.mode == "official_rss_only":
            return [{"status": "hold", "reason": "quota_circuit_breaker", "event_id": str(item.get("event_id", ""))} for item in items]
        source_ids: set[str] = set()
        title_payload = []
        for index, item in enumerate(items[:12]):
            event_id = clean_text(item.get("event_id") or item.get("id") or f"event-{index+1}", 160)
            title = clean_text(item.get("headline") or item.get("title"), 300)
            if not title:
                continue
            source_ids.add(event_id)
            title_payload.append({"event_id": event_id, "title": title})
        if not title_payload:
            return []
        prompt = (
            "以下只提供新聞標題與事件識別碼，不提供任何新聞正文。請使用 Google Search 搜尋台灣或相關地區可核對的公開來源，"
            "依同一事件進行去重與多方平衡；不得使用模型記憶冒充來源。只回傳 JSON object："
            "{\"stories\":[{\"status\":\"publish|hold|reject\",\"event_id\":\"原事件 id\",\"category\":\"分類\","
            "\"headline\":\"標題\",\"timeline\":[{\"publisher\":\"媒體或機構\",\"published_at\":\"ISO-8601或未知\",\"text\":\"短摘錄\"}],"
            "\"summary\":\"摘要\",\"verified_facts\":[],\"claims_a\":[],\"claims_b\":[],\"one_sided_warning\":true,"
            "\"unknowns\":[],\"source_ids\":[\"原事件 id\"],\"source_urls\":[\"本次搜尋結果 HTTPS URL\"],"
            "\"corrections\":[],\"icons\":[],\"charts\":[]}]}\n"
            "INPUT_TITLES=" + json.dumps(title_payload, ensure_ascii=False)
        )
        LOG.info("Gemini generation title_only_events=%d", len(title_payload))
        try:
            generation = self._call(prompt, search=True)
        except GeminiProtocolError as exc:
            LOG.warning("Skipping generation batch: %s", exc)
            return []
        grounding_urls = set(generation.pop("_grounding_urls", []))
        stories = generation.get("stories")
        if not isinstance(stories, list):
            LOG.warning("Skipping batch: generation response missing stories")
            return []
        LOG.info("Gemini generation returned=%d grounding_urls=%d statuses=%s", len(stories), len(grounding_urls),
                 dict(Counter(str(s.get("status", "missing")) for s in stories if isinstance(s, dict))))
        try:
            audit = self._call(
                "獨立稽核以下候選稿，只能使用下列本次 grounding_url 與原標題；不得補入未提供來源。"
                "檢查來源支持、引文、時間、司法或醫療程序、正反欄位、隱私、安全與 JSON schema。"
                "未能核對的稿件改 hold。只回傳同一 JSON 格式。\n"
                "INPUT_TITLES=" + json.dumps(title_payload, ensure_ascii=False) +
                "\nGROUNDING_URLS=" + json.dumps(sorted(grounding_urls), ensure_ascii=True) +
                "\nCANDIDATES=" + json.dumps(stories, ensure_ascii=True), search=True,
            )
        except GeminiProtocolError as exc:
            LOG.warning("Skipping audit batch: %s", exc)
            return []
        audited_urls = set(audit.pop("_grounding_urls", []))
        grounding_urls.update(audited_urls)
        audited = audit.get("stories")
        if not isinstance(audited, list):
            LOG.warning("Skipping batch: audit response missing stories")
            return []
        output = []
        for story in audited:
            if not isinstance(story, dict):
                continue
            result = dict(story)
            errors = validate_story(result, source_ids, grounding_urls)
            if errors:
                result["status"] = "hold"
                result["programmatic_errors"] = errors
            output.append(result)
        LOG.info("Gemini audit returned=%d statuses=%s", len(output), dict(Counter(str(s.get("status", "missing")) for s in output)))
        return output


def highlight(text: str, claim_color: str) -> dict[str, str]:
    colors = {"verified": "yellow", "a": "blue", "b": "orange"}
    if claim_color not in colors:
        raise ValueError("claim_color must be verified, a, or b")
    return {"text": text, "color": colors[claim_color]}


def semantic_icon(code: str) -> str:
    if code not in ALLOWED_ICONS:
        raise ValueError("Icon code is not allowlisted")
    return f"[ICON:{code}]"
