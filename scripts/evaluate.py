"""Evaluate a single-frame checkpoint on one held-out session."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from parkour_ai.dataset import ACTIONS, load_samples  # noqa: E402
from parkour_ai.model import classification_metrics, load_model, predict_image  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate best.pt on a held-out session")
    parser.add_argument("--checkpoint", default="artifacts/best.pt")
    parser.add_argument("--data", default="data")
    parser.add_argument("--session", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    checkpoint_path = ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    network, checkpoint, device = load_model(checkpoint_path, device_name=args.device)
    session = args.session or (checkpoint.get("validation_sessions") or [None])[0]
    if not session:
        raise ValueError("No --session supplied and the checkpoint does not record a validation session.")
    samples, warnings = load_samples(ROOT / args.data, max_action_frame_age_ms=80)
    samples = [sample for sample in samples if sample.session_id == session]
    if not samples:
        raise ValueError(f"No samples found for session {session!r}")

    confusion = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)
    index = {action: position for position, action in enumerate(ACTIONS)}
    for sample in samples:
        with Image.open(sample.image_path) as source:
            action, _confidence = predict_image(
                network, source.convert("RGB"), int(checkpoint["image_size"]), device
            )
        confusion[index[sample.action], index[action]] += 1

    metrics = classification_metrics(confusion)
    report = {
        "checkpoint": str(checkpoint_path),
        "backbone": checkpoint.get("backbone", "resnet18"),
        "session": session,
        "sample_count": len(samples),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "per_class": metrics["per_class"],
        "confusion_matrix": confusion.tolist(),
        "train_sessions": checkpoint.get("train_sessions"),
        "validation_sessions": checkpoint.get("validation_sessions"),
        "data_warnings": warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
