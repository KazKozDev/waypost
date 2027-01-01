"""Shared claims and the independent observations supporting their verdicts."""
from __future__ import annotations

import json

from .evidence import board_attachment, evidence_errors, file_hashes, observations


def sources(entry):
    return entry.get("sources") or ([entry["source"]] if entry.get("source") else [])


def invalidate(board, entry):
    """Dependencies always point to older entries, so one forward pass suffices."""
    changed = {entry["id"]}
    for item in board:
        if item["id"] in changed or changed.intersection(item.get("depends_on_entries", [])):
            changed.add(item["id"])
            item.setdefault("history", []).append({
                "version": item.get("version", 1), "text": item["text"], "status": item["status"],
                "sources": list(sources(item)), "receipt": item.get("receipt")})
            item["status"] = "pending"
            item["version"] = item.get("version", 0) + 1
            item.pop("receipt", None)


def publish(board, task, revision, author, text, attachments, *, entry_id=None, dependencies=()):
    # Resume an attempt that already posted evidence using the original board format.
    for e in board:
        if (e.get("task_id") is None and e["kind"] == "fact" and e.get("source")
                and e["author"] == author and e["text"] == text):
            e.update(task_id=task, revision=revision, sources=[e["source"]], version=1, status="pending")
    existing = [e for e in board if e.get("task_id") == task and e.get("revision") == revision
                and e["kind"] == "fact"]
    entry = next((e for e in existing if (e["id"] == entry_id if entry_id else e["text"] == text)), None)
    if entry_id and not entry:
        raise ValueError("Unknown claim for this task and requirements revision")
    number = entry["id"] if entry else len(board) + 1
    parents = sorted(set(dependencies)) if dependencies else (entry or {}).get("depends_on_entries", [])
    if not set(parents) <= {e["id"] for e in existing if e["id"] < number}:
        raise ValueError("Claim dependencies must refer to earlier claims of this task")
    if not entry:
        entry = {"id": number, "kind": "fact", "task_id": task, "revision": revision,
                 "text": text, "author": author, "status": "pending", "version": 1, "sources": [],
                 "depends_on_entries": parents}
        board.append(entry)
    if entry["text"] != text or entry.get("depends_on_entries", []) != parents:
        invalidate(board, entry)
        entry.update(text=text, sources=[], author=author)
        entry.pop("source", None)
    entry["depends_on_entries"] = parents
    for attachment in attachments:
        if attachment not in entry["sources"]:
            entry["sources"].append(attachment)
    if entry["sources"]:
        entry["source"] = entry["sources"][0]  # older readers use the primary attachment
    return entry


def review_sources(decision, available, root):
    attachments = []
    for ref in decision["evidence"]:
        tool, page = available.get(ref.get("observation_id"), (None, {}))
        if tool == "fetch_url" and ref.get("excerpt") in (page.get("url"), page.get("requested_url")):
            continue  # URL metadata alone cannot anchor a decision
        try:
            attachments.append(board_attachment(available, ref, root))
        except ValueError:
            return []
    return attachments


def _matches(entry, decision):
    if decision.get("entry_id"):
        return decision["entry_id"] == entry["id"] and decision["claim"] == entry["text"]
    # A checker may paraphrase the claim while citing exactly its passage:
    # the same spans, or (run output, old records) its exact text.
    cited = {tuple(sorted(s.get("span_ids") or [])) for s in sources(entry)} - {()}
    return decision["claim"] == entry["text"] or any(
        (r.get("excerpt") or "").split() == entry["text"].split()
        or (r.get("span_ids") and tuple(sorted(r["span_ids"])) in cited) for r in decision["evidence"])


def _covers_entry(entry, attachments, kind, files):
    if kind == "build":
        targets = [s["artifact_hashes"] for s in sources(entry) if s.get("artifact_hashes")]
        return any(set(a.get("artifact_hashes", {})).intersection(files)
                   and all(a["artifact_hashes"].get(p) == h for p, h in version.items())
                   for a in attachments for version in targets)
    urls = {s.get("url") for s in sources(entry) if s.get("url")}
    return any(s.get("url") in urls for s in attachments)


def review_claims(board, entries, versions, record, key, kind, root, files, accepted):
    """Persist grounded decisions, including the good claims in a rejected answer."""
    available = observations(record)
    problems = []
    decisions = (record.get("outcome") or {}).get("checked_claims", [])
    for entry in entries:
        if entry["version"] != versions[entry["id"]]:
            continue
        for decision in decisions:
            if not _matches(entry, decision):
                continue
            verdict = decision.get("verdict") or ("confirmed" if accepted else None)
            if not verdict or (verdict == "disputed" and not decision.get("reason")):
                continue
            attachments = review_sources(decision, available, root)
            if not _covers_entry(entry, attachments, kind, files):
                continue
            reviewed = " ".join(s["url"] for s in attachments if "url" in s)
            subset = {**record, "outcome": {"checked_claims": [decision]}}
            if evidence_errors(subset, kind, reviewed, root, files):
                continue
            parents = entry.get("depends_on_entries", [])
            if verdict == "confirmed" and any(e["status"] != "confirmed" for e in board if e["id"] in parents):
                continue
            if verdict == "disputed":
                invalidate(board, entry)
                problems.append(f"#{entry['id']} {entry['text']} — {decision['reason']}")
            entry.update(status=verdict, receipt={"checker": key, "decision": decision, "sources": attachments})
            break
    return problems


def retained_record(record, confirmed, records):
    """Namespace previous checker observations when validating coverage of a repaired answer."""
    history = list(record.get("history", []))
    decisions = list((record.get("outcome") or {}).get("checked_claims", []))
    for entry in confirmed:
        receipt = entry["receipt"]
        available = observations(records.get(receipt["checker"], {}))
        decision = receipt["decision"]
        refs = []
        for ref in decision["evidence"]:
            if ref.get("span_ids"):
                # Spans need only the document to count as opened here.
                doc = str(ref["span_ids"][0]).partition(":")[0]
                unique = f"prior:{entry['id']}:{doc}"
                history.extend([{"action": {"tool": "fetch_url"}}, {"observation_id": unique, "observation": json.dumps(
                    {"doc_id": doc, "status": 200, "spans": []})}])
                refs.append(ref)
                continue
            obs = ref["observation_id"]
            if obs not in available:
                continue
            tool, data = available[obs]
            unique = f"prior:{entry['id']}:{obs}"
            history.extend([{"action": {"tool": tool}}, {"observation_id": unique, "observation": json.dumps(data)}])
            refs.append({**ref, "observation_id": unique})
        if refs:
            decisions.append({**decision, "evidence": refs})
    return {"history": history, "outcome": {"checked_claims": decisions}}


def current_claims(board, task, revision, root):
    entries = [e for e in board if e.get("task_id") == task and e.get("revision") == revision
               and e["kind"] == "fact"]
    for e in entries:
        if e["status"] == "confirmed" and any(
                hashes != file_hashes(root, list(hashes)) for src in e["receipt"]["sources"]
                if (hashes := src.get("artifact_hashes"))):
            invalidate(board, e)
    return entries
