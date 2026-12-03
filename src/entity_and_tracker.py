"""Conservative public-entity indexing and two-way story follow-up links."""
from __future__ import annotations

import json
import re
import tempfile
import os
from pathlib import Path
from typing import Any, Mapping

ALLOWED_RECORD_TYPES = {"public_office", "policy_or_budget_record", "official_statement", "investigation_status", "indictment_status", "court_decision", "final_judgment", "correction"}
ALLOWED_STATUSES = {"allegation", "under_investigation", "indicted", "trial_pending", "appeal_pending", "judgment_not_final", "final_judgment", "acquitted", "withdrawn", "corrected"}
FORBIDDEN_KEYS = {"national_id", "address", "private_address", "phone", "personal_phone", "family_details"}


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".index-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def update_entity_index(index_path: str | Path, entity_id: str, record: Mapping[str, Any], identity_evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Append a sourced public-interest record after strict identity and source checks."""
    path = Path(index_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    entities = data.get("entities")
    if not isinstance(entities, list):
        raise ValueError("Invalid entity index")
    matches = [e for e in entities if e.get("id") == entity_id]
    if len(matches) != 1:
        raise ValueError("Entity ID must already exist exactly once; names never create or merge entities")
    if not identity_evidence.get("authoritative_identifier") and len(identity_evidence.get("distinguishing_attributes", [])) < 2:
        raise ValueError("Identity resolution needs an authoritative ID or two distinguishing attributes")
    if not record.get("source_id") or not record.get("source_url") or not str(record["source_url"]).startswith("https://"):
        raise ValueError("A source ID and HTTPS source URL are required")
    if not record.get("date") or not record.get("status_as_of"):
        raise ValueError("Record date and procedural status-as-of date are required")
    if record.get("type") not in ALLOWED_RECORD_TYPES or record.get("status") not in ALLOWED_STATUSES:
        raise ValueError("Unsupported record type or procedural status")
    if any(str(key).lower() in FORBIDDEN_KEYS for key in record):
        raise ValueError("Private or sensitive personal fields are prohibited")
    if record.get("status") == "indicted" and record.get("asserts_guilt"):
        raise ValueError("Indictment must not be equated with guilt")
    entity = matches[0]
    records = entity.setdefault("records", [])
    fingerprint = (record["source_id"], record["type"], record["date"], record["status"])
    if any((r.get("source_id"), r.get("type"), r.get("date"), r.get("status")) == fingerprint for r in records):
        return entity
    records.append(dict(record))
    _atomic_json(path, data)
    return entity


def link_follow_up(old_story: Mapping[str, Any], new_story: Mapping[str, Any], old_path: str | Path, new_path: str | Path, relation: str = "follow_up") -> None:
    """Persist reciprocal links; callers retain/version the historical story."""
    old_id, new_id = str(old_story.get("event_id", "")), str(new_story.get("event_id", ""))
    if not old_id or not new_id or old_id == new_id:
        raise ValueError("Distinct, non-empty event IDs required")
    old_file, new_file = Path(old_path), Path(new_path)
    old_data = json.loads(old_file.read_text(encoding="utf-8"))
    new_data = json.loads(new_file.read_text(encoding="utf-8"))
    old_links = old_data.setdefault("follow_ups", [])
    new_links = new_data.setdefault("follow_ups", [])
    if not any(x.get("event_id") == new_id for x in old_links):
        old_links.append({"event_id": new_id, "relation": relation, "direction": "newer"})
    if not any(x.get("event_id") == old_id for x in new_links):
        new_links.append({"event_id": old_id, "relation": relation, "direction": "older"})
    new_data["context_from_event_id"] = old_id
    _atomic_json(old_file, old_data)
    _atomic_json(new_file, new_data)


def entity_profile(entity: Mapping[str, Any]) -> dict[str, Any]:
    """Public profile projection: avoid dumping unapproved private fields."""
    return {k: entity.get(k) for k in ("id", "display_name", "aliases", "jurisdiction", "roles", "records") if k in entity}
