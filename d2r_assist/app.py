from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

import cv2
import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None  # type: ignore[assignment]

from .config import resolve_rapidocr_config
from .helpers.filter import (
    Detection,
    ItemRarity,
    MatchedDetection,
    OverlayItem,
    build_filter_index,
    load_filter_terms,
    match_overlay_items,
)
from .helpers.ocr import create_ocr_engine, run_ocr
from .helpers.window import (
    Rect,
    Region,
    apply_region_to_rect,
    bring_window_to_front,
    capture_window,
    find_window_rect,
    list_visible_windows,
    normalize_region,
)
from .ui.overlay_controller import OverlayController
from .ui.ui import ConfigUI
from .helpers.utils import floats_differ


RAPIDOCR_CONFIG = "config/rapidocr.yaml"
OCR_FILTER_ITEMS = "config/overlay_items.txt"
DIABLO_LABEL = "Diablo II: Resurrected"

OVERLAY_RECT_COLOR = (0, 255, 0)
DEFAULT_SAMPLE_COLOR = (0, 0, 0)
ALPHA_STROKE = 200


class GPUSupport:
    """Description of the runtime GPU capabilities."""

    def __init__(self, torch_cuda: bool, ort_cuda: bool, providers: Tuple[str, ...]) -> None:
        self.torch_cuda = torch_cuda
        self.ort_cuda = ort_cuda
        self.providers = providers

    @property
    def available(self) -> bool:
        return self.torch_cuda or self.ort_cuda

    def __bool__(self) -> bool:  # pragma: no cover - convenience hook
        return self.available


class WindowSelection:
    """User-selected capture configuration."""

    def __init__(self, title: str, region: Optional[Region], use_gpu: bool, ui: ConfigUI) -> None:
        self.title = title
        self.region = region
        self.use_gpu = use_gpu
        self.ui = ui


class FilterState:
    """Filter configuration that can be updated from the UI."""

    def __init__(
        self,
        overlay_items: List[OverlayItem],
        show_all_text: bool,
        fuzzy_cutoff: float,
        min_confidence: float,
        overlay_path: Optional[str] = None,
    ) -> None:
        self.overlay_items = list(overlay_items)
        self.show_all_text = show_all_text
        self.fuzzy_cutoff = fuzzy_cutoff
        self.min_confidence = min_confidence
        self.overlay_path = overlay_path
        self.index: Optional[Dict[str, List[str]]] = None
        self._overlay_mtime: Optional[float] = None
        self.refresh_index()
        if overlay_path:
            self._overlay_mtime = self._capture_overlay_mtime()

    @property
    def terms(self) -> List[str]:
        return [item.term for item in self.overlay_items]

    @property
    def active_filters(self) -> List[OverlayItem]:
        return [] if self.show_all_text else self.overlay_items

    def refresh_index(self) -> None:
        normalized = [item.normalized for item in self.active_filters]
        self.index = build_filter_index(normalized) if normalized else None

    def apply_from_ui(self, *, show_all_text: bool, fuzzy_cutoff: float, min_confidence: float) -> bool:
        show_all_changed = False
        if show_all_text != self.show_all_text:
            self.show_all_text = show_all_text
            self.refresh_index()
            show_all_changed = True
        if floats_differ(fuzzy_cutoff, self.fuzzy_cutoff):
            self.fuzzy_cutoff = fuzzy_cutoff
        if floats_differ(min_confidence, self.min_confidence):
            self.min_confidence = min_confidence
        return show_all_changed

    def reload_filters_if_changed(self) -> bool:
        if not self.overlay_path:
            return False
        new_mtime = self._capture_overlay_mtime()
        if new_mtime == self._overlay_mtime:
            return False
        self.overlay_items = load_filter_terms(self.overlay_path)
        self._overlay_mtime = new_mtime
        self.refresh_index()
        return True

    def _capture_overlay_mtime(self) -> Optional[float]:
        try:
            overlay_path = Path(self.overlay_path)
        except TypeError:
            return None
        try:
            return overlay_path.stat().st_mtime
        except OSError:
            return None


class CaptureSession:
    """Mutable state shared across the capture loop."""

    def __init__(
        self,
        hwnd: int,
        window_rect: Rect,
        normalized_region: Optional[Region],
        capture_rect: Rect,
        overlay: OverlayController,
        ocr_engine: Any,
        filter_state: FilterState,
        ui: Optional[ConfigUI],
    ) -> None:
        self.hwnd = hwnd
        self.window_rect = window_rect
        self.normalized_region = normalized_region
        self.capture_rect = capture_rect
        self.overlay = overlay
        self.ocr_engine = ocr_engine
        self.filter_state = filter_state
        self.ui = ui

    def close(self) -> None:
        self.overlay.close()
        if self.ui is not None:
            self.ui.close()


def _sample_text_color(
    image: np.ndarray,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    default: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    if image is None or image.ndim < 3:
        return default
    height, width = image.shape[:2]
    if x_min >= width or y_min >= height:
        return default
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(width, x_max)
    y_max = min(height, y_max)
    if x_min >= x_max or y_min >= y_max:
        return default
    sample_region = image[y_min:y_max, x_min:x_max]
    if sample_region.size == 0:
        return default
    mean_color = sample_region.reshape(-1, 3).mean(axis=0)
    return tuple(int(max(0, min(255, round(c)))) for c in mean_color)


def _estimate_rarity(color: Tuple[int, int, int]) -> ItemRarity | None:
    pixel = np.array([[color]], dtype=np.uint8)
    hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if (s <= 65 and v >= 100) or (s <= 45 and v >= 80):
        return ItemRarity.BASE
    if 12 <= h <= 30 and s >= 70 and v >= 100:
        return ItemRarity.RUNE
    if 26 <= h <= 50 and s >= 60 and v >= 120:
        return ItemRarity.UNIQUE
    if 50 <= h <= 85 and s >= 60 and v >= 80:
        return ItemRarity.SET
    if 90 <= h <= 130 and s >= 80 and v >= 70:
        return ItemRarity.MAGIC
    return None


def _matches_required_rarity(
    entries: Tuple[OverlayItem, ...], detected: ItemRarity | None
) -> bool:
    if not entries:
        return True
    return any(
        entry.rarity is None or (detected is not None and entry.rarity == detected)
        for entry in entries
    )


def render_overlay_frame(
    results: List[MatchedDetection],
    size: Tuple[int, int],
    *,
    show_labels: bool,
    image: np.ndarray | None = None,
) -> np.ndarray:
    width, height = size
    color = np.zeros((height, width, 3), dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.uint8)

    for match in results:
        xs = [int(point[0]) for point in match.bbox]
        ys = [int(point[1]) for point in match.bbox]
        x_min = max(0, min(xs))
        x_max = min(width - 1, max(xs))
        y_min = max(0, min(ys))
        y_max = min(height - 1, max(ys))
        if x_min >= width or y_min >= height:
            continue
        if x_max <= x_min or y_max <= y_min:
            continue

        if match.matches:
            requires_color = any(entry.rarity is not None for entry in match.matches)
            detected_rarity = None
            if requires_color and image is not None:
                sampled_color = _sample_text_color(image, x_min, y_min, x_max, y_max, DEFAULT_SAMPLE_COLOR)
                detected_rarity = _estimate_rarity(sampled_color)
            if not _matches_required_rarity(match.matches, detected_rarity):
                continue

        cv2.rectangle(color, (x_min, y_min), (x_max, y_max), OVERLAY_RECT_COLOR, 2)
        cv2.rectangle(alpha, (x_min, y_min), (x_max, y_max), ALPHA_STROKE, 2)

        if not show_labels:
            continue

        y_label = y_min - 10 if y_min - 10 > 0 else y_max + 20
        label = f"{match.text} ({match.confidence:.2f})"
        cv2.putText(
            color,
            label,
            (x_min, y_label),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            OVERLAY_RECT_COLOR,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            alpha,
            label,
            (x_min, y_label),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            255,
            1,
            cv2.LINE_AA,
        )

    frame = np.zeros((height, width, 4), dtype=np.uint8)
    frame[:, :, :3] = color
    frame[:, :, 3] = alpha
    return frame

def report_filter_state(state: FilterState, *, leading_newline: bool = False) -> None:
    prefix = "\n" if leading_newline else ""
    if state.show_all_text:
        print(f"{prefix}Showing all OCR text. Matches will ignore the item filter.")
    elif state.terms:
        print(f"{prefix}Loaded overlay text filter: {len(state.terms)}")
    else:
        print(f"{prefix}Overlay text filter is empty; all OCR text will be shown.")


def determine_gpu_support() -> GPUSupport:
    providers: Tuple[str, ...] = tuple(ort.get_available_providers()) if ort else ()
    torch_cuda_available = bool(torch and torch.cuda.is_available())
    cuda_provider_available = "CUDAExecutionProvider" in providers
    return GPUSupport(torch_cuda_available, cuda_provider_available, providers)


def resolve_window_selection(gpu: GPUSupport) -> Optional[WindowSelection]:
    window_titles = list_visible_windows(filter=DIABLO_LABEL)
    if not window_titles:
        print("No visible windows detected.", file=sys.stderr)

    config_ui = ConfigUI(window_titles, gpu.available)
    config_data = config_ui.wait_for_start()
    if config_data is None:
        print("Configuration window closed before start.")
        config_ui.close()
        return None

    selected_title = str(config_data.get("title", "")).strip()
    if not selected_title:
        print("No window was selected; exiting.", file=sys.stderr)
        config_ui.close()
        return None

    region_value = config_data.get("region")
    if isinstance(region_value, (list, tuple)) and len(region_value) == 4:
        selected_region = (int(region_value[0]), int(region_value[1]), int(region_value[2]), int(region_value[3]))
    else:
        selected_region = None

    requested_gpu = bool(config_data.get("use_gpu", False))
    use_gpu = requested_gpu and gpu.available

    return WindowSelection(selected_title, selected_region, use_gpu, config_ui)


def create_session(selection: WindowSelection) -> Optional[CaptureSession]:
    window_info = find_window_rect(selection.title)
    if window_info is None:
        print(f"Could not find a visible window with title containing: {selection.title!r}", file=sys.stderr)
        selection.ui.close()
        return None

    window_hwnd, window_rect = window_info
    print(f"Target window: {selection.title}")
    bring_window_to_front(window_hwnd)

    normalized_region = normalize_region(window_rect, selection.region)
    capture_rect = apply_region_to_rect(window_rect, normalized_region)
    if normalized_region:
        x, y, width, height = normalized_region
        print(f"Capture region offset=({x}, {y}), size={width}x{height}")

    config_path = resolve_rapidocr_config(RAPIDOCR_CONFIG)
    ocr_engine = create_ocr_engine(selection.use_gpu, str(config_path) if config_path else None)
    print(f"OCR backend: {'GPU' if selection.use_gpu else 'CPU'}")

    filter_items = load_filter_terms(OCR_FILTER_ITEMS)
    filter_state = FilterState(
        overlay_items=filter_items,
        show_all_text=selection.ui.show_all_text,
        fuzzy_cutoff=selection.ui.fuzzy_cutoff,
        min_confidence=selection.ui.min_confidence,
        overlay_path=OCR_FILTER_ITEMS,
    )
    report_filter_state(filter_state)

    overlay = OverlayController(capture_rect)

    return CaptureSession(
        hwnd=window_hwnd,
        window_rect=window_rect,
        normalized_region=normalized_region,
        capture_rect=capture_rect,
        overlay=overlay,
        ocr_engine=ocr_engine,
        filter_state=filter_state,
        ui=selection.ui,
    )


def run_capture_loop(session: CaptureSession) -> None:
    overlay = session.overlay
    config_ui = session.ui
    filter_state = session.filter_state

    while True:
        if config_ui:
            if config_ui.closed:
                print("\nConfiguration window closed; stopping.")
                break
            if config_ui.stop_requested:
                print("\nCapture stop requested; exiting.")
                break
            if config_ui.paused:
                overlay.set_visible(False)
                time.sleep(0.05)
                continue
            show_all_changed = filter_state.apply_from_ui(
                show_all_text=config_ui.show_all_text,
                fuzzy_cutoff=config_ui.fuzzy_cutoff,
                min_confidence=config_ui.min_confidence,
            )
            if show_all_changed:
                report_filter_state(filter_state, leading_newline=True)
            overlay_enabled = config_ui.overlay_enabled
            show_labels = config_ui.show_labels
        else:
            overlay_enabled = True
            show_labels = True

        if filter_state.reload_filters_if_changed():
            report_filter_state(filter_state, leading_newline=True)

        overlay.set_visible(False)
        try:
            rgb_image = capture_window(session.window_rect, session.normalized_region, hwnd=session.hwnd)
        except Exception as exc:
            print(f"\nFailed to capture window: {exc}", file=sys.stderr)
            time.sleep(0.05)
            continue
        finally:
            overlay.set_visible(overlay_enabled)

        if not overlay_enabled:
            continue

        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        detections = list(run_ocr(session.ocr_engine, bgr_image))
        if filter_state.min_confidence > 0.0:
            detections = [det for det in detections if len(det) >= 3 and det[2] >= filter_state.min_confidence]
        filtered_results = match_overlay_items(
            detections,
            filter_state.active_filters,
            filter_state.index,
            cutoff=filter_state.fuzzy_cutoff,
        )

        overlay_frame = render_overlay_frame(
            filtered_results,
            overlay.size,
            show_labels=show_labels,
            image=bgr_image,
        )
        overlay.update(overlay_frame)


def run() -> int:
    gpu_support = determine_gpu_support()
    selection = resolve_window_selection(gpu_support)
    if selection is None:
        return 0

    session = create_session(selection)
    if session is None:
        return 1

    try:
        run_capture_loop(session)
    finally:
        session.close()

    return 0
