"""Pipeline entry point that installs strict Gemini transport and run telemetry."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ai_editor
from safe_ai_editor import AIEditor as StrictAIEditor

# pipeline imports AIEditor from this module; replace it before importing pipeline.
ai_editor.AIEditor = StrictAIEditor
import pipeline  # noqa: E402

LOG = logging.getLogger("news_pipeline")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _error_class(exc: Exception) -> str:
    name = type(exc).__name__.casefold()
    if "gemini" in name or "api" in name:
        return "gemini_error"
    if isinstance(exc, (ValueError, json.JSONDecodeError)):
        return "validation_or_json_error"
    if isinstance(exc, (OSError, IOError)):
        return "file_io_error"
    return "pipeline_error"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = pipeline.parse_args()
    started_at = datetime.now(timezone.utc).isoformat()
    metrics: dict[str, Any] = {"input_events": 0, "returned": 0, "errors": {}}
    editor = None
    original_editor = pipeline.AIEditor

    class MeteredAIEditor(StrictAIEditor):
        def __init__(self, *editor_args: Any, **editor_kwargs: Any) -> None:
            super().__init__(*editor_args, **editor_kwargs)
            self.pipeline_metrics = metrics

    pipeline.AIEditor = MeteredAIEditor
    failure = None
    try:
        counts = pipeline.run(args.mode, args.gemini_api_key or os.getenv("GEMINI_API_KEY"))
        print(json.dumps({"mode": args.mode, "counts": counts}, ensure_ascii=False))
        return_code = 0
    except Exception as exc:
        failure = _error_class(exc)
        metrics["errors"][failure] = metrics["errors"].get(failure, 0) + 1
        LOG.exception("Pipeline failed; classified as %s", failure)
        return_code = 1
    finally:
        telemetry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "started_at": started_at,
            "mode": args.mode,
            "input_events": metrics["input_events"],
            "returned": metrics["returned"],
            "error_classification": metrics["errors"],
            "status": "error" if failure else "success",
        }
        _atomic_json(pipeline.ROOT / "docs" / "pipeline_telemetry.json", telemetry)
        pipeline.AIEditor = original_editor
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
