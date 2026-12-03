"""Strict Gemini JSON transport for the publishing pipeline.

This adapter keeps the existing evidence and schema validation and reads only
textual response parts. Models that do not support JSON MIME mode use the same
JSON-only prompt contract without the unsupported MIME setting.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from google.genai import types

from ai_editor import AIEditor as _AIEditor, GeminiJSONError

LOG = logging.getLogger("news_ai_editor")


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
            inline_data = getattr(part, "inline_data", None)
            if inline_data is not None:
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
    """Detect only the model capability error; don't expose the API body in logs."""
    message = str(exc).casefold()
    return "json mode is not enabled for this model" in message or "json mode is not supported for this model" in message


class AIEditor(_AIEditor):
    """Existing editor with a strict JSON-only Gemini response contract."""

    def _generate(self, model: str, prompt: str) -> dict[str, Any]:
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
            # The request prompt still requires raw JSON; retry once without the
            # unsupported MIME option and retain strict textual JSON parsing.
            LOG.warning(
                "Gemini model does not support JSON MIME mode; retrying with prompt-only JSON contract"
            )
            response = self.client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=8192,
                    temperature=0.2,
                ),
            )
        return _response_json(response)

    def edit_batch(self, items: Any, quota_root: str = ".") -> list[dict[str, Any]]:
        result = super().edit_batch(items, quota_root)
        self.pipeline_metrics["input_events"] += len(items)
        self.pipeline_metrics["returned"] += len(result)
        if items and not result:
            self.pipeline_metrics["errors"]["gemini_batch_skipped"] = (
                self.pipeline_metrics["errors"].get("gemini_batch_skipped", 0) + 1
            )
        for story in result:
            if isinstance(story, dict):
                for error in story.get("programmatic_errors", []):
                    if isinstance(error, str):
                        key = f"validation:{error}"
                        self.pipeline_metrics["errors"][key] = self.pipeline_metrics["errors"].get(key, 0) + 1
        return result

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pipeline_metrics = {"input_events": 0, "returned": 0, "errors": {}}
