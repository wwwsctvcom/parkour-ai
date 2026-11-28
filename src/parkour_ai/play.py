"""Real-time behavioral-cloning inference with Torch or OpenVINO."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from PIL import Image

from parkour_ai.device.adb import AdbDevice
from parkour_ai.preprocess import crop_game_view
from parkour_ai.window import is_target_window_focused


def load_model(checkpoint_path: str | Path, device_name: str | None = None):
    from parkour_ai.model import load_model as load

    return load(checkpoint_path, device_name=device_name)


def predict_image(*args, **kwargs):
    from parkour_ai.model import predict_image as predict

    return predict(*args, **kwargs)


def run_policy(
    device: AdbDevice,
    model_path: str | Path,
    target_window_title: str,
    capture_region: list[int] | tuple[int, int, int, int] | None,
    action_settings: dict[str, float | int],
    *,
    capture_device: AdbDevice | None = None,
    exclude_regions: list[list[int]] | tuple[tuple[int, int, int, int], ...] = (),
    interval_ms: int = 40,
    confidence_threshold: float = 0.5,
    cooldown_ms: int = 450,
    repeat_after_ms: int = 950,
    execute: bool = False,
    stop_event=None,
    focus_check: Callable[[str], bool] = is_target_window_focused,
    require_foreground: bool = True,
    device_name: str | None = None,
    capture_contract: dict | None = None,
    observation_source: str | None = None,
    allow_observation_mismatch: bool = False,
    backend: str = "torch",
    openvino_dir: str | Path | None = None,
    openvino_precision: str = "int8",
    openvino_device: str = "CPU",
    openvino_threads: int = 0,
    openvino_streams: int = 1,
) -> dict:
    if interval_ms < 30 or cooldown_ms < 0 or repeat_after_ms < 0:
        raise ValueError("invalid play timing configuration")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")
    backend = str(backend).casefold()
    if backend not in {"torch", "openvino"}:
        raise ValueError(f"Unsupported inference backend: {backend!r}")

    predictor = None
    network = None
    if backend == "openvino":
        if openvino_dir is None:
            raise ValueError("openvino_dir is required for the OpenVINO backend")
        from parkour_ai.ov_backend import OpenVINOBackend, ir_path_for

        predictor = OpenVINOBackend(
            model_path,
            ir_path_for(openvino_dir, openvino_precision),
            device=openvino_device,
            threads=openvino_threads,
            num_streams=openvino_streams,
        )
        checkpoint = predictor.metadata
        runtime_label = predictor.describe
    else:
        network, checkpoint, torch_device = load_model(model_path, device_name=device_name)
        runtime_label = str(torch_device)

    expected_contract = json.dumps(capture_contract or {}, sort_keys=True, separators=(",", ":"))
    if checkpoint.get("crop_contract", "{}") != expected_contract:
        raise ValueError("Configured crop/exclusion ROI does not match the trained checkpoint crop contract.")
    trained_sources = {str(source).casefold() for source in (checkpoint.get("observation_sources") or [])}
    if observation_source and trained_sources and observation_source.casefold() not in trained_sources:
        message = (
            f"Observation source mismatch: model was trained on {sorted(trained_sources)}, "
            f"but runtime uses {observation_source!r}."
        )
        if not allow_observation_mismatch:
            raise ValueError(message + " Pass --allow-observation-mismatch to test anyway.")
        print(f"WARNING: {message} Accuracy may degrade; retrain on this capture source for deployment.")

    validation = checkpoint.get("validation_metrics") or {}
    print(
        f"Loaded {checkpoint.get('backbone', 'resnet18')} on {runtime_label}; backend={backend}; "
        f"macro_f1={float(validation.get('macro_f1', 0.0)):.3f}; "
        f"accuracy={float(validation.get('accuracy', 0.0)):.3f}"
    )
    print("LIVE ACTIONS ENABLED" if execute else "DRY-RUN: actions are logged but not sent to the game")
    if require_foreground:
        print("Focus the MuMu window. Press Ctrl+C to stop.")
    else:
        print("MuMu foreground focus is not required. Press Ctrl+C to stop.")

    reader_device = capture_device or device
    input_device = device
    image_size = int(checkpoint["image_size"])
    action_counts: dict[str, int] = {}
    last_sent_action: str | None = None
    last_sent_time = 0.0
    interval = interval_ms / 1000
    reason = "stopped"
    started_at = time.monotonic()
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            loop_start = time.monotonic()
            if require_foreground and not focus_check(target_window_title):
                print("\rWaiting for MuMu window focus…                             ", end="", flush=True)
                time.sleep(interval)
                continue
            capture_started = time.perf_counter()
            raw_image = reader_device.screenshot().convert("RGB")
            capture_done = time.perf_counter()
            now = time.monotonic()
            game_image = crop_game_view(raw_image, capture_region, exclude_regions)
            inference_started = time.perf_counter()
            if backend == "openvino":
                action, confidence = predictor.predict(game_image)
            else:
                action, confidence = predict_image(network, game_image, image_size, torch_device)
            inference_done = time.perf_counter()

            eligible = confidence >= confidence_threshold and action != "nothing"
            repeat_due = action == last_sent_action and now - last_sent_time >= repeat_after_ms / 1000
            should_send = eligible and now - last_sent_time >= cooldown_ms / 1000 and (
                action != last_sent_action or repeat_due
            )
            print(
                f"\r{action:>7} confidence={confidence:.3f} {'ACTION' if should_send else 'hold'}     ",
                end="",
                flush=True,
            )
            if should_send:
                if execute and require_foreground and not focus_check(target_window_title):
                    print("\nSkipped action because MuMu lost focus")
                else:
                    send_started = time.perf_counter()
                    if execute:
                        input_device.swipe(action, action_settings)
                    send_done = time.perf_counter()
                    latency_ms = (send_started - capture_started) * 1000
                    if execute:
                        print(
                            f"\n[{time.strftime('%H:%M:%S')}] SENT {action} via {type(input_device).__name__} "
                            f"conf={confidence:.3f} capture={((capture_done - capture_started) * 1000):.1f}ms "
                            f"infer={((inference_done - inference_started) * 1000):.1f}ms "
                            f"latency~={latency_ms:.1f}ms "
                            f"input_call={((send_done - send_started) * 1000):.1f}ms"
                        )
                    else:
                        print(f"\nWould send {action} (dry-run)")
                    last_sent_action, last_sent_time = action, now
                    action_counts[action] = action_counts.get(action, 0) + 1
            time.sleep(max(0.0, interval - (time.monotonic() - loop_start)))
    except KeyboardInterrupt:
        reason = "keyboard_interrupt"
    finally:
        record = {
            "backend": backend,
            "runtime": runtime_label,
            "end_reason": reason,
            "duration_seconds": round(time.monotonic() - started_at, 3),
            "action_counts": action_counts,
        }
        print("\n" + json.dumps(record, ensure_ascii=False))
    return record
