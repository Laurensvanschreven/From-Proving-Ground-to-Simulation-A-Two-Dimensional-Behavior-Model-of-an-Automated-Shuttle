"""Cached data with a fingerprint of its sources; a stale cache stops with the command that
rebuilds it."""
import hashlib
import os
import pickle
from typing import Any


class StaleCacheError(Exception):
    """Raised when a cached file is missing or was built from different sources."""


def fingerprint(*sources: Any) -> str:
    """SHA-256 over the given sources. A source that is an existing file path contributes the
    file's content; anything else contributes its repr (strings, numbers, versions)."""
    digest = hashlib.sha256()
    for source in sources:
        if isinstance(source, str) and os.path.isfile(source):
            with open(source, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
        else:
            digest.update(repr(source).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def save(path: str, data: Any, source_fingerprint: str) -> None:
    """Write `data` and its fingerprint to `path`."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"fingerprint": source_fingerprint, "data": data}, f)


def load(path: str, expected_fingerprint: str, rebuild_command: str) -> Any:
    """Cached data at path; StaleCacheError naming rebuild_command if missing or stale."""
    if not os.path.exists(path):
        raise StaleCacheError(f"{path} does not exist; run `{rebuild_command}`")
    with open(path, "rb") as f:
        stored = pickle.load(f)
    if stored.get("fingerprint") != expected_fingerprint:
        raise StaleCacheError(f"{path} is out of date; run `{rebuild_command}`")
    return stored["data"]
