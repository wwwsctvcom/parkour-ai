"""OpenVINO CPU inference backend for the deployed single-frame SFT checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from parkour_ai.preprocess import model_input_array

PRECISIONS = ("fp32", "int8")


def load_checkpoint_metadata(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load only checkpoint metadata; no model weights are materialized."""
    import torch

    try:
        metadata = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        metadata = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(metadata, dict):
        raise ValueError(f"Checkpoint metadata is not a dict: {checkpoint_path}")
    return metadata


def ir_path_for(directory: str | Path, precision: str) -> Path:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    return Path(directory) / f"best_{precision}.xml"


def softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max(axis=-1, keepdims=True)
    exponent = np.exp(values)
    return exponent / exponent.sum(axis=-1, keepdims=True)


class OpenVINOBackend:
    """Static-shape IR inference with a persistent request and numpy preprocessing."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        ir_path: str | Path,
        *,
        device: str = "CPU",
        threads: int = 0,
        num_streams: int = 1,
    ) -> None:
        metadata = load_checkpoint_metadata(checkpoint_path)
        self.metadata = metadata
        self.actions = tuple(str(action) for action in metadata["actions"])
        self.image_size = int(metadata["image_size"])
        self.ir_path = Path(ir_path)
        if not self.ir_path.is_file():
            raise FileNotFoundError(
                f"OpenVINO IR not found: {self.ir_path}. "
                "Run `python -m parkour_ai export-openvino` first."
            )

        import openvino as ov

        self._ov = ov
        config: dict[str, Any] = {
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": max(1, int(num_streams)),
        }
        if threads > 0:
            config["INFERENCE_NUM_THREADS"] = int(threads)
        self._core = ov.Core()
        self._compiled = self._core.compile_model(str(self.ir_path), str(device), config)
        self._request = self._compiled.create_infer_request()
        self._input_port = self._compiled.input(0)
        self._input_tensor = None
        self._input_shape: tuple[int, ...] | None = None

    @property
    def describe(self) -> str:
        return f"openvino:{self.ir_path.name}"

    def predict(self, image: Image.Image) -> tuple[str, float]:
        batch = model_input_array(image, self.image_size)
        if self._input_tensor is None or self._input_shape != batch.shape:
            self._input_tensor = self._ov.Tensor(batch)
            self._input_shape = batch.shape
        else:
            self._input_tensor.data[:] = batch
        self._request.set_tensor(self._input_port, self._input_tensor)
        self._request.infer()
        logits = np.asarray(self._request.get_output_tensor(0).data)[0]
        probabilities = softmax(logits)
        index = int(probabilities.argmax())
        return self.actions[index], float(probabilities[index])
