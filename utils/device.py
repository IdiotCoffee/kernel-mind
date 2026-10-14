"""Compute-device helpers."""

from __future__ import annotations

import os


def get_device() -> str:
    """
    Return a usable torch device.

    Prefers DEVICE env (cpu|cuda|auto). Falls back to cpu when CUDA is
    unavailable or the installed torch build has no CUDA support.
    """
    forced = os.getenv("DEVICE", "auto").strip().lower()

    if forced == "cpu":
        return "cpu"

    if forced in {"cuda", "auto", ""}:
        try:
            import torch

            if not torch.cuda.is_available():
                return "cpu"
            # Verify the build can actually allocate on CUDA
            torch.zeros(1, device="cuda")
            return "cuda"
        except Exception:
            return "cpu"

    return "cpu"
