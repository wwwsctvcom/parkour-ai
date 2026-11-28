"""Convert the single-frame SFT checkpoint into deployable OpenVINO IR files."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from parkour_ai.dataset import load_samples
from parkour_ai.ov_backend import load_checkpoint_metadata
from parkour_ai.preprocess import model_input_array


PRECISION_CHOICES = ("fp32", "int8", "both")


def _calibration_samples(data_root: str | Path, limit: int) -> list:
    """Stratify across actions so INT8 sees every class and idle backgrounds."""
    samples, _warnings = load_samples(data_root, max_action_frame_age_ms=80)
    grouped: dict[str, list] = {}
    for sample in samples:
        grouped.setdefault(sample.action, []).append(sample)
    per_action = max(1, limit // max(1, len(grouped)))
    chosen: list = []
    for rows in grouped.values():
        step = max(1, len(rows) // per_action)
        chosen.extend(rows[::step][:per_action])
    return chosen


def _calibration_dataset(samples: Iterable, image_size: int):
    import nncf

    def transform(sample):
        with Image.open(sample.image_path) as source:
            image = source.convert("RGB")
        return model_input_array(image, image_size)

    return nncf.Dataset(list(samples), transform)


def export_openvino(
    checkpoint_path: str | Path,
    output_dir: str | Path = "artifacts/openvino",
    *,
    precision: str = "both",
    data_root: str | Path = "data",
    calibration_samples: int = 256,
    compress_to_fp16: bool = False,
) -> dict[str, Any]:
    """Write static-shape FP32 and/or INT8 IR plus a deployment metadata file."""
    if precision not in PRECISION_CHOICES:
        raise ValueError(f"precision must be one of {PRECISION_CHOICES}, got {precision!r}")
    import openvino as ov
    import torch

    from parkour_ai.model import create_model

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    metadata = load_checkpoint_metadata(checkpoint_path)
    image_size = int(metadata["image_size"])
    backbone = metadata.get("backbone", "resnet18")
    network = create_model(pretrained=False)
    network.load_state_dict(metadata["state_dict"])
    network.eval()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 3, image_size, image_size)
    ov_model = ov.convert_model(network, example_input=example)
    # Static shapes let the CPU plugin avoid per-inference shape specialization.
    ov_model.reshape({0: [1, 3, image_size, image_size]})

    written: dict[str, str] = {}
    fp32_xml = output_dir / "best_fp32.xml"
    ov.save_model(ov_model, fp32_xml, compress_to_fp16=compress_to_fp16)
    written["fp32"] = str(fp32_xml)

    calibration_count = 0
    if precision in ("int8", "both"):
        import nncf

        chosen = _calibration_samples(data_root, calibration_samples)
        if not chosen:
            raise ValueError("No calibration samples available; collect data before exporting INT8.")
        calibration_count = len(chosen)
        quantized = nncf.quantize(
            ov_model,
            _calibration_dataset(chosen, image_size),
            subset_size=calibration_count,
        )
        int8_xml = output_dir / "best_int8.xml"
        ov.save_model(quantized, int8_xml)
        written["int8"] = str(int8_xml)

    deployment = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(checkpoint_path.resolve()),
        "backbone": backbone,
        "image_size": image_size,
        "actions": list(metadata.get("actions") or []),
        "validation": {
            "accuracy": metadata.get("best_validation_accuracy"),
            "macro_f1": metadata.get("best_validation_macro_f1"),
            "balanced_accuracy": (metadata.get("validation_metrics") or {}).get("balanced_accuracy"),
        },
        "observation_sources": metadata.get("observation_sources"),
        "crop_contract": metadata.get("crop_contract"),
        "ir": written,
        "calibration_samples": calibration_count,
        "compress_to_fp16": bool(compress_to_fp16),
    }
    (output_dir / "deployment.json").write_text(
        json.dumps(deployment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return deployment
