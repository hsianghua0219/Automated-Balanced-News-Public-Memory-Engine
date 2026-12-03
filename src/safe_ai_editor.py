"""Strict Gemini JSON transport for the publishing pipeline.

Selects a text-capable Flash model, enforces textual JSON parsing, honors
provider retry hints, and retries transient service outages with bounded backoff.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from google import genai
from google.genai import types

import ai_editor as base_ai_editor
from ai_editor import AIEditor as _AIEditor, GeminiJSONError

LOG = logging.getLogger("news_ai_editor")
NON_TEXT_MODEL_MARKERS = ("tts", "audio", "speech", "image", "embedding", "transcription", "live")
RETRY_HINT_RE = re.compile(r"retry in\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)


def _response_json(response: Any) -> dict[str, Any]:
    candidates = getattr(response, "candidates", None) or []
    text_parts: list[str] = []
    has_inline_data = False
    finish_reasons: list[str] = []
    for candidate in candidates:
        reason = getattr(candidate, "finish_reason", None)
        if reason is not None:
            finish_reasons.append(str(getattr(reason, "name", reason)))
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "inline_data", None) is not None:
                has_inline_data = True
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str):
                text_parts.append(part_text)

    text = "".join(text_parts)
    finish_reason = ",".join(finish_reasons) if finish_reasons else "unknown"
    if has_inline_data or not text.strip():
        LOG.warning(
            "Skipping Gemini batch: candidates=%d finish_reason=%s text_length=%d inline_data=%s",
            len(candidates), finish_reason, len(text), has_inline_data,
        )
        raise GeminiJSONError("non_text_or_empty_response")
    try:
        parsed = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        LOG.warning(
            "Skipping Gemini batch: invalid_json candidates=%d finish_reason=%s text_length=%d",
            len(candidates), finish_reason, len(text),
        )
        raise GeminiJSONError("invalid_json") from exc
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        if all(isinstance(item, dict) and "action" in item for item in parsed):
            return {"decisions": parsed}
        return {"stories": parsed}
    raise GeminiJSONError("invalid_json_root")


def _json_mode_unsupported(exc: Exception) -> bool:
    message = str(exc).casefold()
    return "json mode is not enabled for this model" in message or "json mode is not supported for this model" in message


def _is_text_flash_model(model: Any) -> bool:
    name = str(getattr(model, "name", "") or "").removeprefix("models/")
    if not name or "flash" not in name.casefold():
        return False
    if any(marker in name.casefold() for marker in NON_TEXT_MODEL_MARKERS):
        return False
    actions = getattr(model, "supported_actions", None) or getattr(model, "supported_generation_methods", None)
    return actions is not None and any(
        str(action).replace("_", "").casefold() == "generatecontent" for action in actions
    )


def _discover_text_flash_model(client: Any, exclude: set[str] | None = None) -> str:
    excluded = exclude or set()
    candidates = [
        str(getattr(model, "name", "") or "").removeprefix("models/")
        for model in client.models.list()
        if _is_text_flash_model(model)
        and str(getattr(model, "name", "") or "").removeprefix("models/") not in excluded
    ]
    if not candidates:
        raise RuntimeError("Gemini API listed no text-capable Flash model with generateContent support")
    selected = max(candidates, key=lambda name: (base_ai_editor._version_rank(name), name))
    LOG.info("Discovered text-capable Gemini Flash model: %s (%d candidates)", selected, len(candidates))
    return selected


class AIEditor(_AIEditor):
    """Existing editor with a strict JSON-only Gemini response contract."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._json_mime_unsupported = False
        requested_model = kwargs.get("model") or (args[2] if len(args) > 2 else None) or os.getenv("GEMINI_MODEL")
        client = kwargs.get("client") or (args[3] if len(args) > 3 else None)
        if not requested_model:
            api_key = os.getenv("GEMINI_API_KEY")
            if client is None and api_key:
                client = genai.Client(api_key=api_key)
                kwargs["client"] = client
            if client is not None:
                kwargs["model"] = _discover_text_flash_model(client)
        super().__init__(*args, **kwargs)
        # Space calls across the free-tier input-token/minute window.
        self.request_interval_seconds = max(60.0, self.request_interval_seconds)
        self.pipeline_metrics = {"input_events": 0, "returned": 0, "errors": {}}

    def _generate(self, model: str, prompt: str) -> dict[str, Any]:
        if not self._json_mime_unsupported:
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=8192,
                        temperature=0.2,
                        response_mime_type="application/json",
                    ),
                )
            except Exception as exc:
                if not _json_mode_unsupported(exc):
                    raise
                self._json_mime_unsupported = True
                LOG.warning("Gemini model does not support JSON MIME mode; retrying with prompt-only JSON contract")
            else:
                return _response_json(response)

        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=8192, temperature=0.2),
        )
        return _response_json(response)

    @staticmethod
    def _is_transient_server_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        try:
            status = int(code)
        except (TypeError, ValueError):
            status = 0
        return status in {500, 502, 503, 504} or type(exc).__name__.casefold() == "servererror"

    @staticmethod
    def _retry_delay(exc: Exception, default: float) -> float:
        match = RETRY_HINT_RE.search(str(exc))
        if match:
            return min(300.0, max(default, float(match.group(1)) + 1.0))
        return default

    def _call(self, prompt: str) -> dict[str, Any]:
        prompt = base_ai_editor.JSON_ONLY + "\n\n" + base_ai_editor.clean_text(prompt) + "\n\n" + base_ai_editor.JSON_ONLY
        attempts, refreshed_model = 0, False
        while True:
            self._pace()
            self._last_request_at = time.monotonic()
            try:
                result = self._generate(self.model, prompt)
                self.quota.record_ai_call()
                return result
            except GeminiJSONError:
                raise
            except Exception as exc:
                # Avoid logging provider bodies or source content.
                LOG.error("Gemini request failed model=%s error_class=%s", self.model, type(exc).__name__)
                if self._is_not_found(exc) and not refreshed_model:
                    LOG.warning("Refreshing text-capable model list once after 404")
                    self.model = _discover_text_flash_model(self.client, exclude={self.model})
                    refreshed_model = True
                    self._json_mime_unsupported = False
                    continue

                transient_server_error = self._is_transient_server_error(exc)
                rate_limited = self._is_rate_limited(exc)
                if (transient_server_error or rate_limited) and attempts < self.max_retries:
                    attempts += 1
                    if transient_server_error:
                        # Short exponential backoff; _pace() additionally keeps
                        # calls separated by at least the token-quota interval.
                        default_delay = min(90.0, 15.0 * (2 ** (attempts - 1)))
                        delay = self._retry_delay(exc, default_delay)
                        category = "temporary server outage"
                    else:
                        delay = self._retry_delay(exc, self.retry_delay_seconds)
                        category = "rate limit"
                    LOG.warning("Gemini %s; waiting %.1fs before retry %d/%d", category, delay, attempts, self.max_retries)
                    time.sleep(delay)
                    continue
                raise

    def edit_batch(self, items: Any, quota_root: str = ".") -> list[dict[str, Any]]:
        try:
            result = super().edit_batch(items, quota_root)
        except Exception as exc:
            self.pipeline_metrics["input_events"] += len(items)
            key = "gemini_rate_limit" if self._is_rate_limited(exc) else "gemini_request_error"
            self.pipeline_metrics["errors"][key] = self.pipeline_metrics["errors"].get(key, 0) + 1
            raise
        self.pipeline_metrics["input_events"] += len(items)
        self.pipeline_metrics["returned"] += len(result)
        if items and not result:
            self.pipeline_metrics["errors"]["gemini_batch_skipped"] = self.pipeline_metrics["errors"].get("gemini_batch_skipped", 0) + 1
        for story in result:
            if isinstance(story, dict):
                for error in story.get("programmatic_errors", []):
                    if isinstance(error, str):
                        key = f"validation:{error}"
                        self.pipeline_metrics["errors"][key] = self.pipeline_metrics["errors"].get(key, 0) + 1
        return result
