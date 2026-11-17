"""Validate checker references against actual, successful tool observations.

This verifies provenance, not semantic truth: the independent checker still
judges whether each cited passage supports the claim and satisfies the task.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


def file_hashes(root: Path, files: list[str]) -> dict[str, str]:
    result = {}
    for name in files:
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            continue
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def observations(record: dict) -> dict:
    found = {}
    action = {}
    for item in record.get("history", []):
        if "action" in item:
            action = item["action"]
        elif "observation" in item:
            try:
                data = json.loads(item["observation"])
            except (ValueError, TypeError):
                continue
            if isinstance(data, dict) and not data.get("error"):
                found[item.get("observation_id", "")] = (action.get("tool"), data)
    return found


def evidence_errors(record: dict, kind: str, answer: str, root: Path,
                    files: list[str]) -> list[str]:
    claims = (record.get("outcome") or {}).get("checked_claims") or []
    available = observations(record)
    cited = {u.rstrip('.,;:') for u in re.findall(r'https?://[^\s<>\[\]()"\']+', answer)}
    opened, executed = set(), set()
    errors = []
    if not claims:
        return ["No checked_claims linking conclusions to tool observations"]
    for claim in claims:
        for ref in claim.get("evidence", []):
            pair = available.get(ref.get("observation_id"))
            if not pair:
                errors.append("Evidence references a missing or failed observation")
                continue
            tool, data = pair
            text = ""
            if tool == "fetch_url" and data.get("status") == 200 and data.get("content"):
                text = data["content"]
                opened.update(filter(None, (data.get("url"), data.get("requested_url"))))
                if data.get("date_conflict"):
                    errors.append("Source publication dates conflict; resolve them before acceptance")
            elif tool in ("run_python", "run_artifact") and data.get("exit_code") == 0 and not data.get("timed_out"):
                text = data.get("output", "")
                if tool == "run_artifact":
                    hashes = data.get("artifact_hashes", {})
                    if hashes and file_hashes(root, list(hashes)) == hashes:
                        executed.update(hashes)
                    else:
                        errors.append("Executed artifact changed or has no hash")
            elif tool == "read_file" and kind not in ("research", "analyze", "build"):
                text = data.get("content", "")
            if not text or ref.get("excerpt", "") not in text:
                errors.append("Evidence excerpt is not in a successful relevant observation")
            if kind == "research" and tool != "fetch_url":
                errors.append("Research claims require a successfully opened source")
            if kind == "analyze" and tool not in ("run_python", "run_artifact"):
                errors.append("Numerical claims require an independent successful calculation")
    if kind == "research" and (not cited or not cited <= opened):
        errors.append("Every cited source must be opened by the checker; source URLs are required")
    if kind == "build" and not executed.intersection(files):
        errors.append("No current deliverable was executed with run_artifact")
    return list(dict.fromkeys(errors))
