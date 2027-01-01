"""Tools of a Hive agent: web search, pages, files of its worktree, images."""
from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
from typing import Any

import httpx

from ..tools import WorkspaceTools

NETWORK_TOOLS = frozenset({"web_search", "fetch_url"})
TOOL_TIMEOUT_S = 30.0
IMAGE_TIMEOUT_S = 90.0
IMAGE_ANSWER_TOKENS = 1500


def _schema(name: str, description: str, required: list[str], **properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


def _text(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


HIVE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    _schema("web_search", "Search the web and return titles, URLs, and snippets.", ["query"],
            query=_text("Search query"),
            window={"type": "string", "enum": ["day", "week", "month", "year"],
                    "description": "Only pages that recent: use it for news, prices and releases"},
            freshness={"type": "string", "enum": ["live", "news", "reference", "stable"],
                       "description": "How long a cached result may be reused (default reference)"}),
    _schema("fetch_url", "Fetch a public http(s) web page or PDF and return readable text.", ["url"],
            url=_text("Public http(s) URL")),
    _schema("look_at_image", "Ask a vision model about an image file. Works whatever your own model is.",
            ["path", "question"], path=_text("Relative path of the image"),
            question=_text("What you need to know from the image")),
    _schema("list_files", "List files inside your isolated git worktree.", [],
            path=_text("Relative directory path")),
    _schema("read_file", "Read a UTF-8 text file from your worktree.", ["path"],
            path=_text("Relative file path"),
            offset={"type": "integer", "description": "First character to return, for long files"}),
    _schema("write_file", "Create or overwrite a UTF-8 text file in your worktree.", ["path", "content"],
            path=_text("Relative file path"), content=_text("Full file content")),
]


class AgentToolbox:
    """Runs the tool calls of one agent inside its worktree."""

    def __init__(self, worktree: Path, *, base_url: str, headers: dict[str, str],
                 privacy: str, allow_network: bool) -> None:
        self._root = worktree.resolve()
        self._base_url = base_url.rstrip("/")
        self._headers = headers
        self._privacy = privacy
        self._files = WorkspaceTools(root=worktree, output_prefix=".", allow_python=False,
                                     allow_network=allow_network, read_only=False, search_url=self._base_url)
        self.schemas = [s for s in HIVE_TOOL_SCHEMAS
                        if allow_network or s["function"]["name"] not in NETWORK_TOOLS]

    def run(self, name: str, arguments: Any) -> str:
        """The result as text; a failure is a result too, the agent reads it."""
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(args, dict):
                raise ValueError("the arguments are not a JSON object")
            args = self._with_relative_path(args)
            if name == "look_at_image":
                return self._look(str(args.get("path", "")), str(args.get("question", "")))
            return str(self._files.execute(name, args, timeout=TOOL_TIMEOUT_S))
        except Exception as exc:  # noqa: BLE001 - any tool failure goes back to the model
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    def _with_relative_path(self, args: dict[str, Any]) -> dict[str, Any]:
        """Models like to name a file by its full path; the tools take relative ones."""
        raw = args.get("path")
        if not isinstance(raw, str) or not Path(raw).is_absolute():
            return args
        path = Path(raw).resolve()
        return {**args, "path": str(path.relative_to(self._root))} if path.is_relative_to(self._root) else args

    def _look(self, name: str, question: str) -> str:
        path = (self._root / name.lstrip("/")).resolve()
        if not path.is_relative_to(self._root) or not path.is_file():
            raise ValueError(f"No such image: {name}")
        mime = mimetypes.guess_type(path.name)[0] or ""
        if not mime.startswith("image/"):
            raise ValueError(f"{name} is not an image")
        url = f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
        response = httpx.post(
            self._base_url + "/chat/completions", headers=self._headers, timeout=IMAGE_TIMEOUT_S,
            json={"model": "auto", "privacy": self._privacy, "max_tokens": IMAGE_ANSWER_TOKENS, "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": question or "Describe this image in detail, with all the text in it."},
                    {"type": "image_url", "image_url": {"url": url}}]}]})
        if response.status_code >= 400:
            raise RuntimeError(f"no vision model could read the image: {response.text[:300]}")
        answer = ((response.json().get("choices") or [{}])[0].get("message") or {}).get("content")
        if not answer:
            raise RuntimeError("the vision model gave no answer")
        return str(answer)
