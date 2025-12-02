"""OCR engine helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Union
from rapidocr_onnxruntime import RapidOCR

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"
DET_MODEL = "en_PP-OCRv3_det_infer.onnx"
REC_MODEL = "en_PP-OCRv4_rec_infer.onnx"


def _resolve_path(filename: Optional[str]) -> Optional[Path]:
    """Return an absolute Path for the requested model if it exists."""
    if not filename:
        return None
    candidate = Path(filename)
    if not candidate.is_absolute():
        candidate = MODELS_DIR / candidate
    if candidate.exists():
        return candidate
    return None


def _runtime_overrides() -> Dict[str, Union[str, Sequence[int]]]:
    overrides: Dict[str, str] = {}

    det_path = _resolve_path(DET_MODEL)
    if det_path is not None:
        overrides["det_model_path"] = str(det_path)

    rec_path = _resolve_path(REC_MODEL)
    if rec_path is not None:
        overrides["rec_model_path"] = str(rec_path)

    return overrides


def create_ocr_engine(use_gpu: bool, config_path: Optional[str] = None) -> RapidOCR:
    """Construct and return a RapidOCR instance configured with bundled models."""
    overrides = {
        "det_use_cuda": use_gpu,
        "cls_use_cuda": use_gpu,
        "rec_use_cuda": use_gpu,
    }
    overrides.update(_runtime_overrides())
    if config_path:
        return RapidOCR(config_path=config_path, **overrides)
    return RapidOCR(**overrides)


def run_ocr(ocr_engine: RapidOCR, bgr_image) -> Sequence:
    raw_results, _ = ocr_engine(bgr_image)
    return raw_results or []
