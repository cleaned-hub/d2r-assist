"""Controller that keeps the overlay window handling isolated."""

from __future__ import annotations

import sys
from typing import Optional, Tuple

import numpy as np

from .overlay import OverlayWindow


class OverlayController:
    """Small wrapper that hides OverlayWindow failure handling."""

    def __init__(self, capture_rect: Tuple[int, int, int, int]) -> None:
        width = max(1, capture_rect[2] - capture_rect[0])
        height = max(1, capture_rect[3] - capture_rect[1])
        self.size = (width, height)
        self._window: Optional[OverlayWindow] = None
        self._visible = True
        try:
            self._window = OverlayWindow(capture_rect)
        except Exception as exc:
            print(f"Failed to create overlay window: {exc}", file=sys.stderr)
            self._window = None
            self._visible = False

    def set_visible(self, visible: bool) -> None:
        self._visible = visible
        if self._window is None:
            return
        try:
            self._window.set_visible(visible)
        except Exception as exc:
            print(f"Failed to set overlay visibility: {exc}", file=sys.stderr)
            self.close()

    def update(self, frame: np.ndarray) -> None:
        if not self._window or not self._visible:
            return
        try:
            self._window.update(frame)
        except Exception as exc:
            print(f"\nFailed to update overlay: {exc}", file=sys.stderr)
            self.close()

    def close(self) -> None:
        if self._window is None:
            return
        try:
            self._window.close()
        except Exception:
            pass
        self._window = None
