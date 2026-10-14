"""In-process cache for loaded repository runtimes."""

from __future__ import annotations

from threading import Lock

_lock = Lock()
_cache: dict[str, object] = {}


def get_runtime(repo_id: str):
    with _lock:
        return _cache.get(repo_id)


def set_runtime(repo_id: str, runtime) -> None:
    with _lock:
        _cache[repo_id] = runtime


def drop_runtime(repo_id: str) -> None:
    with _lock:
        _cache.pop(repo_id, None)


def clear_runtimes() -> None:
    with _lock:
        _cache.clear()
