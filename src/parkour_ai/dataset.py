"""Dataset manifest loading, collision-review filtering, and session splits."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

from parkour_ai.review import active_exclusions, contains_timestamp, rejected_sample_images

ACTIONS = ("left", "right", "jump", "slide", "nothing")


@dataclass(frozen=True)
class Sample:
    image_path: Path
    action: str
    key: str
    session_id: str
    monotonic_ns: int
    crop_contract: str = "{}"
    frame_captured_ns: int | None = None
    frame_id: int | None = None
    label_source: str = "keyboard"
    capture_source: str = "unknown"


def load_samples(
    data_root: str | Path,
    *,
    max_action_frame_age_ms: float | None = None,
    reject_post_key_frames: bool = True,
) -> tuple[list[Sample], list[str]]:
    """Load manifests, excluding reversible review and optional timing outliers.

    ``max_action_frame_age_ms`` filters keyboard samples whose image is too old
    relative to the key event. Post-key fallback frames are rejected by default
    because they can already contain the action's visual effect.
    """
    root = Path(data_root)
    samples: list[Sample] = []
    warnings: list[str] = []
    manifests = sorted(root.glob("sessions/*/manifest.jsonl"))
    if not manifests:
        raise ValueError(f"No session manifests found under {root / 'sessions'}; collect examples first.")
    contracts: set[str] = set()
    excluded_count = 0
    timing_excluded_count = 0

    for manifest in manifests:
        session_dir = manifest.parent
        session_id = session_dir.name
        intervals = active_exclusions(session_dir)
        rejected_images = rejected_sample_images(session_dir)
        for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                action = str(record["action"])
                image_path = (session_dir / record["image"]).resolve()
                recorded_session = str(record["session_id"])
                timestamp_ns = int(record["monotonic_ns"])
                frame_timestamp_ns = int(record.get("frame_captured_ns", timestamp_ns))
                frame_id_value = record.get("frame_id")
                frame_id = int(frame_id_value) if frame_id_value is not None else None
                key = str(record.get("key", "auto" if action == "nothing" else ""))
                label_source = str(record.get("label_source", "idle" if action == "nothing" else "keyboard"))
                capture_source = str(record.get("capture_source", "unknown"))
                contract = json.dumps(record.get("crop_contract", {}), sort_keys=True, separators=(",", ":"))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                warnings.append(f"{manifest}:{line_number}: invalid record ({exc}); skipped")
                continue
            if action not in ACTIONS or recorded_session != session_id:
                warnings.append(f"{manifest}:{line_number}: invalid action/session; skipped")
                continue
            if action != "nothing":
                frame_age = record.get("frame_age_ms")
                frame_offset = record.get("frame_offset_ms")
                if (
                    max_action_frame_age_ms is not None
                    and frame_age is not None
                    and float(frame_age) > max_action_frame_age_ms
                ):
                    timing_excluded_count += 1
                    continue
                if (
                    reject_post_key_frames
                    and frame_offset is not None
                    and float(frame_offset) < 0
                ):
                    timing_excluded_count += 1
                    continue
            if str(record["image"]).replace("\\", "/") in rejected_images:
                excluded_count += 1
                continue
            if contains_timestamp(frame_timestamp_ns, intervals):
                excluded_count += 1
                continue
            if not image_path.is_relative_to(session_dir.resolve()):
                warnings.append(f"{manifest}:{line_number}: image path escapes session directory; skipped")
                continue
            if not image_path.is_file():
                warnings.append(f"{manifest}:{line_number}: missing image {image_path}; skipped")
                continue
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as exc:
                warnings.append(f"{manifest}:{line_number}: invalid image ({exc}); skipped")
                continue
            contracts.add(contract)
            samples.append(
                Sample(
                    image_path,
                    action,
                    key,
                    session_id,
                    timestamp_ns,
                    contract,
                    frame_timestamp_ns,
                    frame_id,
                    label_source,
                    capture_source,
                )
            )

    if excluded_count:
        warnings.append(f"{excluded_count} sample(s) excluded by reversible review/collision intervals")
    if timing_excluded_count:
        warnings.append(
            f"{timing_excluded_count} keyboard sample(s) excluded by timing filter "
            f"(max_age={max_action_frame_age_ms}ms, reject_post_key={reject_post_key_frames})"
        )
    if len(contracts) > 1:
        raise ValueError("Dataset mixes multiple crop/preprocessing contracts; train separate models or recollect consistently.")
    if not samples:
        raise ValueError("No valid image samples found after applying review exclusions.")
    return samples, warnings


def split_by_session(samples: Iterable[Sample], validation_fraction: float, seed: int) -> tuple[list[Sample], list[Sample]]:
    """Split entire sessions so adjacent frames do not leak across sets."""
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.05 and 0.5")
    all_samples = list(samples)
    sessions: dict[str, list[Sample]] = {}
    for sample in all_samples:
        sessions.setdefault(sample.session_id, []).append(sample)
    if len(sessions) < 2:
        raise ValueError("At least two collection sessions are required for a session-held-out validation split.")
    session_ids = list(sessions)
    random.Random(seed).shuffle(session_ids)
    val_count = min(len(session_ids) - 1, max(1, round(len(session_ids) * validation_fraction)))
    val_sessions = set(session_ids[:val_count])
    train = [sample for sample in all_samples if sample.session_id not in val_sessions]
    validation = [sample for sample in all_samples if sample.session_id in val_sessions]
    return train, validation
