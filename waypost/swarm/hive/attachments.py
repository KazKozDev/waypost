"""Files the user gives to a Hive run.

They are committed to the run's own repository, so every agent's worktree
has them, including agents called later.
"""
from __future__ import annotations

import base64
import binascii
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..documents import pdf_text
from .store import HiveStore

FOLDER = "attachments"
MAX_FILES = 10
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TEXT_BYTES = 2_000_000  # what the agents' read_file accepts
MAX_NAME_CHARS = 120
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
TEXT_ENCODINGS = ("utf-8-sig", "cp1251")


@dataclass(frozen=True)
class Attachment:
    name: str
    kind: str  # image, pdf or text
    data: bytes
    text: str | None = None  # what read_file shows for a PDF

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "size": len(self.data)}


def _decode_text(name: str, data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if b"\x00" not in data:
        for encoding in TEXT_ENCODINGS:
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
    raise ValueError(f"{name} cannot be read: attach text, PDF or an image (PNG, JPEG, GIF, WebP)")


def _decode_one(item: Any) -> Attachment:
    if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("data"), str):
        raise ValueError("Each file needs a name and base64 data")
    name = Path(item["name"].replace("\\", "/")).name.strip().lstrip(".")[-MAX_NAME_CHARS:]
    if not name:
        raise ValueError("A file has no name")
    try:
        data = base64.b64decode(item["data"], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{name}: the data is not base64") from exc
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"{name} is larger than {MAX_FILE_BYTES // 1024 // 1024} MB")
    suffix = Path(name).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return Attachment(name, "image", data)
    if suffix == ".pdf":
        try:
            text = pdf_text(data)
        except Exception as exc:  # noqa: BLE001 - pypdf raises many kinds on a broken file
            raise ValueError(f"{name} cannot be read: {exc}") from exc
        if not text.strip():
            raise ValueError(f"{name} cannot be read: it has no text, attach its pages as images")
        return Attachment(name, "pdf", data, text)
    if len(data) > MAX_TEXT_BYTES:
        raise ValueError(f"{name} is larger than {MAX_TEXT_BYTES // 1_000_000} MB, too long for the agents to read")
    return Attachment(name, "text", _decode_text(name, data).encode())


def decode_files(files: Any) -> list[Attachment]:
    """Check what the browser sent. Raises ValueError with a reason to show."""
    if not files:
        return []
    if not isinstance(files, list):
        raise ValueError("files must be a list")
    if len(files) > MAX_FILES:
        raise ValueError(f"Attach at most {MAX_FILES} files at once")
    return [_decode_one(item) for item in files]


def _free_name(folder: Path, name: str) -> str:
    path, number = Path(name), 2
    while (folder / name).exists():
        name = f"{path.stem} ({number}){path.suffix}"
        number += 1
    return name


def write_files(root: Path, files: list[Attachment]) -> list[dict[str, Any]]:
    """Write files into `root/attachments` and describe them for the state."""
    folder = root / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    described: list[dict[str, Any]] = []
    for item in files:
        name = _free_name(folder, item.name)
        (folder / name).write_bytes(item.data)
        if item.text is not None:
            (folder / f"{name}.txt").write_text(item.text, encoding="utf-8")
        described.append({**item.describe(), "name": name})
    return described


def add_to_run(store: HiveStore, state: dict[str, Any], files: list[Attachment]) -> tuple[dict[str, Any], list[str]]:
    """Give files to a run already at work: new state and the files' names."""
    described = write_files(store.root, files)
    subprocess.run(["git", "add", "-f", FOLDER], cwd=store.root, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", "attachments"], cwd=store.root, check=True, capture_output=True)
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=store.root, check=True,
                          capture_output=True, text=True).stdout.strip()
    for info in state["roster"].values():
        target = Path(info["worktree"]) / FOLDER
        target.mkdir(parents=True, exist_ok=True)
        for path in (store.root / FOLDER).iterdir():
            if not (target / path.name).exists():
                (target / path.name).write_bytes(path.read_bytes())
    attached = [*state.get("attachments", []), *described]
    return {**state, "base": base, "attachments": attached}, [d["name"] for d in described]


def attachments_block(state: dict[str, Any]) -> str:
    """The files as the agents' prompt names them, with the tool for each."""
    lines = []
    for item in state.get("attachments") or []:
        path = f"{FOLDER}/{item['name']}"
        how = (f'look_at_image(path="{path}", question=...)' if item["kind"] == "image"
               else f'read_file(path="{path}{".txt" if item["kind"] == "pdf" else ""}")')
        lines.append(f"- {item['name']} ({item['kind']}): {how}")
    return "## Files from the user\n" + "\n".join(lines) + "\n" if lines else ""
