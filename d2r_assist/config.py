"""Configuration helpers for D2R Assist."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple


Region = Tuple[int, int, int, int]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
CONFIG_PATH = CONFIG_DIR / "config.json"


def resolve_rapidocr_config(path: Optional[str]) -> Optional[Path]:
    """Return the RapidOCR config path if it exists; otherwise None."""
    if not path:
        return None

    config_path = Path(path)
    if not config_path.exists():
        print(f"RapidOCR config file not found at {config_path}; using library defaults.")
        return None

    return config_path


def _clean_optional_string(value: object) -> Optional[str]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return None


class UIPreferences:
    DEFAULT_WINDOW_TITLE: Optional[str] = None
    DEFAULT_USE_GPU: bool = True
    DEFAULT_SHOW_OVERLAY: bool = True
    DEFAULT_SHOW_ALL_TEXT: bool = False
    DEFAULT_SHOW_LABELS: bool = True
    DEFAULT_FUZZY_CUTOFF: float = 0.6
    DEFAULT_MIN_CONFIDENCE: float = 0.0

    def __init__(
        self,
        window_title: Optional[str] = DEFAULT_WINDOW_TITLE,
        use_gpu: bool = DEFAULT_USE_GPU,
        show_overlay: bool = DEFAULT_SHOW_OVERLAY,
        show_all_text: bool = DEFAULT_SHOW_ALL_TEXT,
        show_labels: bool = DEFAULT_SHOW_LABELS,
        fuzzy_cutoff: float = DEFAULT_FUZZY_CUTOFF,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        region: Optional[Region] = None,
    ) -> None:
        self.window_title = window_title
        self.use_gpu = use_gpu
        self.show_overlay = show_overlay
        self.show_all_text = show_all_text
        self.show_labels = show_labels
        self.fuzzy_cutoff = fuzzy_cutoff
        self.min_confidence = min_confidence
        self.region = region

    def to_dict(self) -> Dict[str, object]:
        """Convert preferences into a JSON-serializable dict."""
        data: Dict[str, object] = {
            "window_title": self.window_title,
            "use_gpu": self.use_gpu,
            "show_overlay": self.show_overlay,
            "show_all_text": self.show_all_text,
            "show_labels": self.show_labels,
            "fuzzy_cutoff": self.fuzzy_cutoff,
            "min_confidence": self.min_confidence,
        }
        if self.region is not None:
            data["region"] = list(self.region)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "UIPreferences":
        """Create preferences from a dict, clamping values to sane ranges."""

        def clamp(value: float, minimum: float, maximum: float) -> float:
            return max(minimum, min(maximum, value))

        raw_region = data.get("region")
        region_tuple: Optional[Region] = None
        if isinstance(raw_region, (list, tuple)) and len(raw_region) == 4:
            try:
                x, y, width, height = (int(raw_region[0]), int(raw_region[1]), int(raw_region[2]), int(raw_region[3]))
                width = max(1, width)
                height = max(1, height)
                region_tuple = (x, y, width, height)
            except (TypeError, ValueError):
                region_tuple = None

        try:
            fuzzy_value = float(data.get("fuzzy_cutoff", cls.DEFAULT_FUZZY_CUTOFF))
        except (TypeError, ValueError):
            fuzzy_value = cls.DEFAULT_FUZZY_CUTOFF
        fuzzy_value = clamp(fuzzy_value, 0.0, 1.0)

        try:
            confidence_value = float(data.get("min_confidence", cls.DEFAULT_MIN_CONFIDENCE))
        except (TypeError, ValueError):
            confidence_value = cls.DEFAULT_MIN_CONFIDENCE
        confidence_value = clamp(confidence_value, 0.0, 1.0)

        window_title = _clean_optional_string(data.get("window_title"))

        return cls(
            window_title=window_title,
            use_gpu=bool(data.get("use_gpu", cls.DEFAULT_USE_GPU)),
            show_overlay=bool(data.get("show_overlay", cls.DEFAULT_SHOW_OVERLAY)),
            show_all_text=bool(data.get("show_all_text", cls.DEFAULT_SHOW_ALL_TEXT)),
            show_labels=bool(data.get("show_labels", cls.DEFAULT_SHOW_LABELS)),
            fuzzy_cutoff=fuzzy_value,
            min_confidence=confidence_value,
            region=region_tuple,
        )


def load_ui_preferences(path: Optional[Path] = None) -> UIPreferences:
    config_path = Path(path) if path else CONFIG_PATH
    if not config_path.exists():
        return UIPreferences()

    try:
        raw_data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Failed to read UI config ({config_path}): {exc}")
        return UIPreferences()

    if not isinstance(raw_data, dict):
        print(f"Invalid UI config format in {config_path}; using defaults.")
        return UIPreferences()

    return UIPreferences.from_dict(raw_data)


def save_ui_preferences(prefs: UIPreferences) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialized = prefs.to_dict()
    CONFIG_PATH.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
