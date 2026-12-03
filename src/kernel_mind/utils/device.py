"""Compute-device helpers."""

from __future__ import annotations

import os

# Where each model runs when nothing is configured. Only the embedding
# model uses the GPU by default; everything else (reranker, BM25, FAISS,
# graph) stays on the CPU.
TASK_DEFAULTS = {
    "embedding": "auto",
    "reranker": "cpu",
}


def _cuda_usable() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        # Verify the build can actually allocate on CUDA
        torch.zeros(1, device="cuda")
    except Exception:
        return False
    return True


def get_device(task: str = "embedding") -> str:
    """
    Return the torch device for ``task`` ("embedding" or "reranker").

    Resolution order: ``<TASK>_DEVICE`` env (e.g. EMBEDDING_DEVICE), then
    the global ``DEVICE`` env, then ``TASK_DEFAULTS``. Values: cpu|cuda|auto.
    "cuda" and "auto" fall back to cpu when CUDA is unavailable or the
    installed torch build has no CUDA support.
    """
    choice = (
        os.getenv(f"{task.upper()}_DEVICE")
        or os.getenv("DEVICE")
        or TASK_DEFAULTS.get(task, "cpu")
    ).strip().lower()

    if choice in {"cuda", "auto"} and _cuda_usable():
        return "cuda"

    return "cpu"
