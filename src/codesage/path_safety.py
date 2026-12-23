"""Shared filesystem boundary checks, atomic JSON writes, and error sanitization helpers."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any


def is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symbolic link or Windows NTFS junction point."""
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True

    is_junction_fn = getattr(path, "is_junction", None)
    if callable(is_junction_fn):
        try:
            if is_junction_fn():
                return True
        except OSError:
            return True

    return False


def is_within_directory(path: Path, root: Path) -> bool:
    """Return True if resolved path is equal to or strictly inside resolved root."""
    try:
        resolved_path = path.resolve()
        resolved_root = root.resolve()
        return resolved_path == resolved_root or resolved_root in resolved_path.parents
    except (OSError, RuntimeError, ValueError):
        return False


def atomic_write_json(
    target_path: Path,
    payload: Any,
    indent: int = 2,
    ensure_ascii: bool = True,
    trailing_newline: bool = False,
) -> None:
    """Atomically write JSON to target_path using a unique temp file in the same directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=str(target_path.parent),
            prefix=f".{target_path.stem}_tmp_",
            suffix=".json",
            delete=False,
            encoding="utf-8",
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, indent=indent, ensure_ascii=ensure_ascii)
            if trailing_newline:
                tmp_file.write("\n")
            tmp_file.flush()

        for attempt in range(8):
            try:
                os.replace(tmp_path, target_path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.005 * (attempt + 1))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def sanitize_error_message(msg: Any) -> str:
    """Mask host filesystem paths and embedded URL credentials in error or log messages."""
    text = str(msg)
    # Strip embedded credentials from URLs (https://user:pass@host)
    text = re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1[REDACTED_CREDS]@", text, flags=re.IGNORECASE)
    # Mask Windows UNC paths (\\server\share\...)
    text = re.sub(r"\\\\[^\s\"'<>]+", "[REDACTED_PATH]", text)
    # Mask Windows drive paths (e.g. C:\... or C:/...), avoiding 's:/' inside 'https://'
    text = re.sub(r"(?<![a-zA-Z0-9_])[a-zA-Z]:[\\/][^:\s\"'<>]+", "[REDACTED_PATH]", text)
    # Mask POSIX absolute system/home/temp paths
    text = re.sub(
        r"/(?:Users|home|etc|var|private/var|tmp|root|opt|srv|mnt|media)/[^\s\"'<>]+",
        "[REDACTED_PATH]",
        text,
    )
    return text
