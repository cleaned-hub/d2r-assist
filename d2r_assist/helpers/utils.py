"""Utility helpers shared across the capture logic."""

from __future__ import annotations

from typing import Tuple


def floats_differ(a: float, b: float, eps: float = 1e-3) -> bool:
    """Return True when two floats differ beyond the given epsilon."""
    return abs(a - b) > eps

