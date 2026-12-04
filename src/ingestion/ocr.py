"""Local CPU-based OCR wrapper using RapidOCR (ONNXRuntime) with reading-order reconstruction."""

from __future__ import annotations

import logging
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_OCR_INSTANCE: Any = None
_OCR_INIT_FAILED = False


def _get_ocr_engine() -> Any | None:
    """Lazily initialize RapidOCR once; return None cleanly if unavailable or blocked."""
    global _OCR_INSTANCE, _OCR_INIT_FAILED
    if _OCR_INSTANCE is not None:
        return _OCR_INSTANCE
    if _OCR_INIT_FAILED:
        return None
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore import-untyped

        _OCR_INSTANCE = RapidOCR()
        return _OCR_INSTANCE
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning("RapidOCR unavailable (%s); falling back to vision/raw path.", exc)
        _OCR_INIT_FAILED = True
        return None


def is_ocr_available() -> bool:
    """Return True if local RapidOCR can be imported and initialized."""
    return _get_ocr_engine() is not None


def _reconstruct_lines(detections: list[Any]) -> str:
    """Group OCR text boxes into horizontal rows sorted left-to-right for table parsing."""
    items: list[tuple[float, float, float, str]] = []
    heights: list[float] = []

    for det in detections:
        if not det or len(det) < 2:
            continue
        box, text = det[0], str(det[1]).strip()
        if not text:
            continue
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        y_mid = (min(ys) + max(ys)) / 2.0
        x_left = min(xs)
        height = max(1.0, max(ys) - min(ys))
        heights.append(height)
        items.append((y_mid, x_left, height, text))

    if not items:
        return ""

    y_tol = max(8.0, median(heights) * 0.65)
    items.sort(key=lambda it: (it[0], it[1]))

    lines: list[list[tuple[float, float, str]]] = []
    line_anchors: list[float] = []

    for y_mid, x_left, _h, text in items:
        if lines and abs(y_mid - line_anchors[-1]) <= y_tol:
            lines[-1].append((x_left, y_mid, text))
            line_anchors[-1] = sum(p[1] for p in lines[-1]) / len(lines[-1])
        else:
            lines.append([(x_left, y_mid, text)])
            line_anchors.append(y_mid)

    rendered_lines: list[str] = []
    for row in lines:
        row.sort(key=lambda p: p[0])
        rendered_lines.append("    ".join(p[2] for p in row))

    return "\n".join(rendered_lines)


def ocr_image_bytes(image_bytes: bytes) -> str:
    """Extract reading-order text lines locally from encoded image bytes."""
    if not image_bytes:
        return ""
    engine = _get_ocr_engine()
    if engine is None:
        return ""

    from io import BytesIO

    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        arr = np.array(rgb)

    result, _ = engine(arr)
    if not result:
        return ""
    return _reconstruct_lines(result)
