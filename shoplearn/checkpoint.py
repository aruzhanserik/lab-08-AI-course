"""Reading and writing checkpoint files.

A checkpoint is one JSON object::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "...", "data": {...}}

``data`` is ``Trainer.to_dict()``; ``sha256`` is the hash of ``data`` written in a fixed way, so a
file that was cut short or edited by hand is caught. Python's ``json`` writes floats with
``repr``, which reads back to the same bits, and writes ``-inf`` as ``-Infinity``.

Files are written to a temporary file next to the target and then renamed over it, so a crash
in the middle never leaves a half-written checkpoint, and ``--out`` may equal ``--resume``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be used: missing, damaged or of an unknown version."""


def _digest(data: dict[str, Any]) -> str:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save(path: str | Path, data: dict[str, Any]) -> None:
    """Write ``data`` to ``path`` atomically. Raises ``CheckpointError`` if it cannot."""
    path = Path(path)
    doc = {"format": FORMAT, "version": VERSION, "sha256": _digest(data), "data": data}
    directory = path.parent if str(path.parent) else Path(".")
    if not directory.is_dir():
        raise CheckpointError(f"cannot write {path}: folder {directory} does not exist")
    try:
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=directory)
        os.chmod(tmp, 0o644)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(doc, fh)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    except OSError as exc:
        raise CheckpointError(f"cannot write {path}: {exc.strerror or exc}") from exc


def load(path: str | Path) -> dict[str, Any]:
    """Read a checkpoint and return its ``data``. Raises ``CheckpointError`` if unusable."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint {path} does not exist")
    try:
        text = path.read_text(encoding="utf-8")
        doc = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged (not valid JSON)") from exc
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if doc.get("version") != VERSION:
        raise CheckpointError(
            f"checkpoint {path} has format version {doc.get('version')!r}; "
            f"this program reads version {VERSION}")
    data = doc.get("data")
    if not isinstance(data, dict) or doc.get("sha256") != _digest(data):
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    return data
