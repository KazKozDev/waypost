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
            if not isinstance(data, dict) or data.get("error"):
                continue
            tool = action.get("tool")
            if tool == "read_board_source":
                # Only the engine serves this tool, from the saved board attachment.
                tool = "saved_test" if data.get("artifact_hashes") else "fetch_url"
            elif tool == "read_observation":
                parent_id = action.get("arguments", {}).get("observation_id")
                parent_tool, parent = found.get(parent_id, (None, {}))
                passage = data.get("content")
                if (parent_tool == "fetch_url" and data.get("observation_id") == parent_id
                        and isinstance(passage, str) and passage and passage in parent.get("content", "")):
                    tool, data = parent_tool, {**parent, "content": passage}
            found[item.get("observation_id", "")] = (tool, data)
    return found


def cited_urls(answer: str) -> set[str]:
    return {u.rstrip('.,;:') for u in re.findall(r'https?://[^\s<>\[\]()"\']+', answer)}


def source_passage(text: str, excerpt: str) -> str | None:
    """Recover a contiguous source span, allowing only differences in whitespace."""
    if not isinstance(excerpt, str) or not excerpt.strip() or not isinstance(text, str):
        return None
    if excerpt in text:
        return excerpt
    pattern = r"\s+".join(re.escape(word) for word in excerpt.split())
    match = re.search(pattern, text)
    return match.group() if match else None


def source_attachment(available: dict, observation_id: str, excerpt: str) -> dict:
    tool, page = available.get(observation_id, (None, {}))
    if (tool != "fetch_url" or page.get("status") != 200 or not page.get("url")
            or not isinstance(excerpt, str) or len(excerpt) > 2000):
        raise ValueError("Attach an exact passage (1–2000 characters) from a successfully opened source")
    passage = source_passage(page.get("content", ""), excerpt)
    if not passage or len(passage) > 2000:
        raise ValueError("Attach an exact passage (1–2000 characters) from a successfully opened source")
    saved = {k: page[k] for k in ("url", "requested_url", "status", "fetched_at", "published_at",
                                  "date_conflict", "content_hash") if k in page}
    return {**saved, "observation_id": observation_id, "content": passage}


def run_passage(output: str, excerpt: str) -> str | None:
    """The span of a run's output that an excerpt quotes. Agents quote
    several lines as one, joined by " / " or with "..." between them; every
    piece must still be in the output, in order, and what is saved is the
    output itself from the first piece to the last, not the agent's words.
    A live build lost its attempt to "P1DT2H30M -> 95400.0 seconds / PT45S
    -> 45.0" quoted from two lines that said exactly that."""
    if excerpt in output:
        return excerpt
    pieces = [p.strip() for p in re.split(r"\.{3}|…| / |\n", excerpt) if p.strip()]
    start = end = None
    for piece in pieces:
        pattern = r"\s+".join(re.escape(word) for word in piece.split())
        match = re.compile(pattern).search(output, end or 0)
        if not match:
            return None
        start = match.start() if start is None else start
        end = match.end()
    return output[start:end] if start is not None else None


def board_attachment(available: dict, observation_id: str, excerpt: str, root: Path) -> dict:
    tool, data = available.get(observation_id, (None, {}))
    if tool != "run_artifact":
        return source_attachment(available, observation_id, excerpt)
    hashes = data.get("artifact_hashes")
    passage = (run_passage(data.get("output", ""), excerpt)
               if isinstance(excerpt, str) and excerpt.strip() and len(excerpt) <= 2000 else None)
    if (data.get("exit_code") != 0 or data.get("timed_out") or not hashes
            or file_hashes(root, list(hashes)) != hashes
            or not passage or len(passage) > 2000):
        raise ValueError("Attach exact output from a successful run of the current artifact")
    return {"artifact_hashes": hashes, "exit_code": 0, "content": passage,
            "observation_id": observation_id}


def quoted_source_claims(answer: str, available: dict) -> list[dict]:
    """Attach verbatim quotes in ordinary final answers, including saved runs
    from before agents could supply structured references on finish."""
    cited = cited_urls(answer)
    claims = []
    for match in re.finditer(r'«([^»]+)»|“([^”]+)”|"([^"]+)"', answer):
        quote = next(part for part in match.groups() if part is not None)
        if len(quote) > 2000 or not quote.strip():
            continue
        for obs_id, (tool, page) in available.items():
            if (tool == "fetch_url" and page.get("status") == 200
                    and cited.intersection((page.get("url"), page.get("requested_url")))
                    and source_passage(page.get("content", ""), quote)):
                claims.append({"claim": quote, "evidence": [{"observation_id": obs_id, "excerpt": quote}]})
                break
    return claims


def research_findings(record: dict, answer: str, problems: list[str], *, goal: str) -> list[str]:
    """Return only actionable findings tied to the submitted text and an
    independently opened, cited page. Discard unsupported reviewer comments."""
    cited = cited_urls(answer)
    if not cited:
        return [f"Add source URLs for the factual claims in this result: {answer[:300]}"]
    available = observations(record)
    findings = []
    for problem in problems:
        fields = [s.strip() for s in problem.split(" | ", 3)]
        if len(fields) != 4:
            continue
        claim, obs_id, quote, reason = fields
        tool, page = available.get(obs_id, (None, {}))
        missing = claim.removeprefix("MISSING ").strip() if claim.startswith("MISSING ") else ""
        if missing:
            if missing not in goal or missing in answer:
                continue
            url = page.get("url")
        else:
            if not claim or claim not in answer:
                continue
            url = next((u for u in (page.get("requested_url"), page.get("url")) if u in cited), None)
        if not reason or not quote:
            continue
        if tool == "fetch_url" and page.get("status") == 200 and url:
            passage = source_passage(page.get("content", ""), quote)
            if passage:
                findings.append(f"{claim} — {url} — source says “{passage}”. {reason}")
    return findings


def evidence_errors(record: dict, kind: str, answer: str, root: Path,
                    files: list[str]) -> list[str]:
    claims = (record.get("outcome") or {}).get("checked_claims") or []
    available = observations(record)
    cited = cited_urls(answer)
    opened, executed = set(), set()
    url_only = set()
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
            excerpt = ref.get("excerpt", "")
            if tool == "fetch_url" and data.get("status") == 200 and data.get("content"):
                text = data["content"]
                urls = set(filter(None, (data.get("url"), data.get("requested_url"))))
                if data.get("date_conflict"):
                    errors.append("Source publication dates conflict; resolve them before acceptance")
                if kind == "research" and excerpt in urls:
                    url_only.add(excerpt)
                    continue
                excerpt = source_passage(text, excerpt)
                if excerpt:
                    opened.update(urls)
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
            if not excerpt or excerpt not in text:
                errors.append("Evidence excerpt is not in a successful relevant observation")
            if kind == "research" and tool != "fetch_url":
                errors.append("Research claims require a successfully opened source")
            if kind == "analyze" and tool not in ("run_python", "run_artifact"):
                errors.append("Numerical claims require an independent successful calculation")
    if kind == "research" and (not cited or not cited <= opened):
        errors.append("Every cited source must be opened by the checker; source URLs are required")
    if url_only - opened:
        errors.append("A source address also needs a checked passage from that source")
    if kind == "build" and not executed.intersection(files):
        errors.append("No current deliverable was executed with run_artifact")
    return list(dict.fromkeys(errors))
