"""OnnxOCR helpers used by the PPO environment for coins and UI text."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from PIL import Image

_ENGINE = None


def _engine():
    global _ENGINE
    if _ENGINE is None:
        try:
            from onnxocr.onnx_paddleocr import ONNXPaddleOcr
        except ImportError as exc:
            raise RuntimeError(
                "Install OnnxOCR to use the RL environment: uv pip install onnxocr"
            ) from exc
        _ENGINE = ONNXPaddleOcr(
            use_gpu=False,
            use_npu=False,
            use_openvino=False,
            use_angle_cls=False,
            drop_score=0.10,
        )
    return _ENGINE


def _bgr(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()


class CoinReader:
    """Read the coin counter from a normalized HUD region with debounce."""

    def __init__(
        self,
        region: Iterable[float],
        *,
        normalized: bool = True,
        min_score: float = 0.55,
        confirm_score: float = 0.90,
        max_monotonic_jump: int = 500,
    ) -> None:
        self.region = tuple(float(value) for value in region)
        if len(self.region) != 4:
            raise ValueError("coin region must be [left, top, width, height]")
        if not 0.0 <= min_score <= 1.0 or not 0.0 <= confirm_score <= 1.0:
            raise ValueError("OCR score thresholds must be in [0, 1]")
        if max_monotonic_jump <= 0:
            raise ValueError("max_monotonic_jump must be positive")
        self.normalized = normalized
        self.min_score = min_score
        self.confirm_score = confirm_score
        self.max_monotonic_jump = max_monotonic_jump
        self.candidate: int | None = None
        self.streak = 0
        self.stable: int | None = None

    def reset(self) -> None:
        self.candidate = None
        self.streak = 0
        self.stable = None

    def _crop(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        if self.normalized:
            left = round(self.region[0] * width)
            top = round(self.region[1] * height)
            crop_width = round(self.region[2] * width)
            crop_height = round(self.region[3] * height)
        else:
            left, top, crop_width, crop_height = (round(value) for value in self.region)
        if crop_width <= 0 or crop_height <= 0:
            raise ValueError("coin region has zero size")
        return image.crop((left, top, left + crop_width, top + crop_height))

    def read(self, image: Image.Image) -> int | None:
        roi = self._crop(image)
        factor = min(4.0, max(1.0, 256.0 / max(roi.width, roi.height)))
        if factor > 1:
            roi = roi.resize(
                (max(1, round(roi.width * factor)), max(1, round(roi.height * factor))),
                Image.Resampling.BICUBIC,
            )
        array = _bgr(roi)
        result = _engine().ocr(array, det=False, rec=True, cls=False)
        best: tuple[int, float] | None = None
        for page in result or []:
            for item in page or []:
                if not item:
                    continue
                if len(item) == 2 and isinstance(item[0], str):
                    text, score = item[0], item[1]
                else:
                    continue
                digits = "".join(char for char in text if char.isdigit())
                if not digits:
                    continue
                value = int(digits)
                confidence = float(score)
                if best is None or confidence > best[1]:
                    best = (value, confidence)
        if best is None or best[1] < self.min_score:
            return self.stable
        value, confidence = best
        if value == self.candidate:
            self.streak += 1
        else:
            self.candidate = value
            self.streak = 1
        if confidence >= self.confirm_score or self.streak >= 2:
            if self.stable is not None and value > self.stable + self.max_monotonic_jump:
                return self.stable
            self.stable = value
        return self.stable


class ScreenTextReader:
    """Detect and recognize UI text in a full ADB screenshot."""

    def read(self, image: Image.Image) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        array = _bgr(image)
        result = _engine().ocr(array, det=True, rec=True, cls=False)
        rows: list[tuple[str, float, tuple[float, float, float, float]]] = []
        for page in result or []:
            for item in page or []:
                if len(item) < 2 or not isinstance(item[1], (list, tuple)):
                    continue
                box, (text, score) = item[0], item[1]
                xs = [float(point[0]) for point in box]
                ys = [float(point[1]) for point in box]
                rows.append(
                    (str(text), float(score), (min(xs), min(ys), max(xs), max(ys)))
                )
        return rows

    def find(
        self,
        image: Image.Image,
        keywords: Iterable[str],
        *,
        min_score: float = 0.30,
    ) -> tuple[str, float, float] | None:
        width, height = image.size
        for text, score, (left, top, right, bottom) in self.read(image):
            if score < min_score:
                continue
            if any(keyword in text for keyword in keywords):
                return text, (left + right) / 2 / width, (top + bottom) / 2 / height
        return None
