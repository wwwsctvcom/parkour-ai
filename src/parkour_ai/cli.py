"""Command-line interface for collection, training, and MuMu inference."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from parkour_ai.collector import DemonstrationCollector
from parkour_ai.device import create_device
from parkour_ai.play import run_policy
from parkour_ai.window import foreground_window_title

DEFAULT_TRAINING_OUTPUT = "artifacts/best.pt"


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        fallback = Path("config.example.yaml")
        if config_path.name == "config.yaml" and fallback.is_file():
            print(f"Config {config_path} not found; using {fallback} defaults.")
            config_path = fallback
        else:
            raise FileNotFoundError(
                f"Config file not found: {config_path}. Copy config.example.yaml to config.yaml first."
            )
    with config_path.open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source) or {}
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    return config


def _section(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section {key!r} must be a mapping.")
    return value


def _regions(config: dict[str, Any]) -> tuple[list[int] | None, list[list[int]]]:
    game = _section(config, "game")
    region = _capture_region(config)
    excludes = game.get("exclude_regions", [])
    if not isinstance(excludes, list):
        raise ValueError("game.exclude_regions must be a list of rectangles")
    parsed = []
    for index, item in enumerate(excludes):
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            raise ValueError(f"game.exclude_regions[{index}] must be [left, top, width, height]")
        values = [int(value) for value in item]
        if values[0] < 0 or values[1] < 0 or values[2] <= 0 or values[3] <= 0:
            raise ValueError(f"game.exclude_regions[{index}] has invalid coordinates")
        parsed.append(values)
    return region, parsed


def _capture_contract(region: list[int] | None, excludes: list[list[int]]) -> dict[str, Any]:
    return {"capture_region": region, "exclude_regions": excludes, "version": 1}


def _devices(config: dict[str, Any]):
    return create_device(config)


def _target_title(config: dict[str, Any]) -> str:
    title = str(_section(config, "game").get("target_window_title", "")).strip()
    if not title:
        raise ValueError("Set game.target_window_title in config.yaml to gate capture and live control.")
    return title


def _auto_focus_game(config: dict[str, Any], purpose: str) -> bool:
    """Bring MuMu forward so no manual click is needed before capture or play."""
    if not bool(_section(config, "game").get("auto_focus", True)):
        return False
    from parkour_ai.window import focus_window

    title = _target_title(config)
    for _attempt in range(8):
        if focus_window(title):
            print(f"Auto-focused MuMu for {purpose}.")
            return True
        time.sleep(0.25)
    print(f"Could not auto-focus MuMu for {purpose}; click the game window once.")
    return False


def _capture_region(config: dict[str, Any]) -> list[int] | None:
    region = _section(config, "game").get("capture_region")
    if region is None:
        return None
    if not isinstance(region, (tuple, list)) or len(region) != 4:
        raise ValueError("game.capture_region must be null or [left, top, width, height].")
    try:
        parsed = [int(value) for value in region]
    except (TypeError, ValueError) as exc:
        raise ValueError("game.capture_region values must be integers.") from exc
    if parsed[0] < 0 or parsed[1] < 0 or parsed[2] <= 0 or parsed[3] <= 0:
        raise ValueError("game.capture_region must be [left>=0, top>=0, width>0, height>0].")
    return parsed


def _training_output_path(config: dict[str, Any]) -> Path:
    """Stable path for the single best checkpoint used by both train and play."""
    value = _section(config, "training").get("output", DEFAULT_TRAINING_OUTPUT)
    return Path(str(value))


def _resolve_training_init(
    settings: dict[str, Any], output_path: Path, *, fresh: bool = False
) -> tuple[str | None, bool]:
    """Return (checkpoint to initialize from, whether it is the existing best output).

    Default behavior: if training.output already exists, reload it and continue
    fine-tuning from those best weights. Only write a new checkpoint if the new
    run beats its previous best macro F1.
    """
    configured = settings.get("init_checkpoint")
    if configured:
        checkpoint = str(configured)
        return checkpoint, Path(checkpoint).resolve() == output_path.resolve()
    auto_resume = bool(settings.get("auto_resume", True))
    if not fresh and auto_resume and output_path.is_file():
        return str(output_path), True
    return None, False


def _resolve_play_model(config: dict[str, Any], model_path: str | Path | None) -> Path:
    """Use --model, then play.model, then the training best checkpoint."""
    if model_path:
        candidate = Path(model_path)
    else:
        configured = _section(config, "play").get("model")
        candidate = Path(str(configured)) if configured else _training_output_path(config)
    if not candidate.is_file():
        raise FileNotFoundError(
            f"No model found at {candidate}. Run `python -m parkour_ai train` first, "
            "or pass `--model <checkpoint.pt>`."
        )
    return candidate


def command_check(config: dict[str, Any]) -> None:
    capture, control = _devices(config)
    capture.connect()
    if control is not capture:
        control.connect()
    width, height = capture.screen_size()
    print(f"Screenshot provider: {_section(config, 'device').get('screenshot', 'adb')}")
    print(f"Control provider: {_section(config, 'device').get('control', 'adb')}")
    if hasattr(capture, "describe"):
        print(f"Window target: {capture.describe()}")
    print(f"Emulator display: {width}x{height}")
    print(f"Foreground window: {foreground_window_title()!r}")
    print(f"Target title fragment: {_target_title(config)!r}")
    print("Capture test…")
    image = capture.screenshot()
    print(f"Screenshot received: {image.width}x{image.height} RGB")
    region, excludes = _regions(config)
    if region:
        left, top, crop_width, crop_height = region
        if left + crop_width > image.width or top + crop_height > image.height:
            raise ValueError(f"Configured capture region {region} is outside display {image.size}.")
        print(f"Configured model crop: {crop_width}x{crop_height}; excluded overlays: {len(excludes)}")
    print("Check passed. This command does not send gameplay input.")


def command_collect(config: dict[str, Any]) -> None:
    capture, _control = _devices(config)
    capture.connect()
    collector_settings = _section(config, "collector")
    action_keys = collector_settings.get("actions", {})
    if not isinstance(action_keys, dict) or not action_keys:
        raise ValueError("Set collector.actions to keyboard-to-action mappings in config.yaml.")
    region, excludes = _regions(config)
    collector = DemonstrationCollector(
        device=capture,
        data_root=_section(config, "paths").get("data", "data"),
        action_keys={str(key): str(action) for key, action in action_keys.items()},
        target_window_title=_target_title(config),
        interval_ms=int(collector_settings.get("interval_ms", 40)),
        ring_buffer_seconds=float(collector_settings.get("ring_buffer_seconds", 2.0)),
        max_frame_age_ms=int(collector_settings.get("max_frame_age_ms", 80)),
        capture_region=region,
        exclude_regions=excludes,
        nothing_sample_interval_ms=int(collector_settings.get("nothing_sample_interval_ms", 350)),
        idle_grace_ms=int(collector_settings.get("idle_grace_ms", 180)),
        review_frame_interval_ms=int(collector_settings.get("review_frame_interval_ms", 200)),
        review_max_dimension=int(collector_settings.get("review_max_dimension", 640)),
        review_jpeg_quality=int(collector_settings.get("review_jpeg_quality", 75)),
        collision_lookback_seconds=float(collector_settings.get("collision_lookback_seconds", 6.0)),
        collision_post_roll_seconds=float(collector_settings.get("collision_post_roll_seconds", 3.0)),
        collision_undo_window_seconds=float(collector_settings.get("collision_undo_window_seconds", 15.0)),
        collision_key=str(collector_settings.get("collision_key", "f9")),
        collision_undo_key=str(collector_settings.get("collision_undo_key", "f10")),
        undo_key=str(collector_settings.get("undo_key", "f11")),
        capture_source=str(_section(config, "device").get("screenshot", "adb")),
    )
    print(f"Connected; display={capture.screen_size()[0]}x{capture.screen_size()[1]}")
    _auto_focus_game(config, "collection")
    collector.run()


def command_train(config: dict[str, Any], device_name: str | None, fresh: bool = False) -> None:
    from parkour_ai.dataset import ACTIONS
    from parkour_ai.model import train_model

    settings = _section(config, "training")
    weights = str(settings.get("weights", "DEFAULT")).casefold()
    if weights not in {"default", "none"}:
        raise ValueError("training.weights must be DEFAULT or none.")
    output_path = _training_output_path(config)
    init_checkpoint, resume_existing = _resolve_training_init(settings, output_path, fresh=fresh)
    if resume_existing:
        print(f"Continuing from existing best checkpoint: {output_path}")
    elif init_checkpoint:
        print(f"Initializing from checkpoint: {init_checkpoint}")
    elif fresh:
        print("Fresh training requested; ignoring any existing best checkpoint.")
    elif output_path.is_file():
        print(f"Existing best checkpoint at {output_path} ignored (auto_resume=false).")
    else:
        print("No existing best checkpoint; starting from pretrained weights.")
    result = train_model(
        data_root=_section(config, "paths").get("data", "data"),
        output_path=output_path,
        image_size=int(settings.get("image_size", 224)),
        batch_size=int(settings.get("batch_size", 16)),
        epochs=int(settings.get("epochs", 12)),
        learning_rate=float(settings.get("learning_rate", 3e-4)),
        validation_fraction=float(settings.get("validation_fraction", 0.2)),
        seed=int(settings.get("seed", 42)),
        num_workers=int(settings.get("num_workers", 0)),
        pretrained=weights == "default",
        device_name=device_name,
        horizontal_flip_probability=float(settings.get("horizontal_flip_probability", 0.25)),
        color_jitter_strength=float(settings.get("color_jitter_strength", 0.10)),
        class_balance_power=float(settings.get("class_balance_power", 0.5)),
        max_action_frame_age_ms=(
            float(settings["max_action_frame_age_ms"])
            if settings.get("max_action_frame_age_ms") is not None
            else 80
        ),
        init_checkpoint=init_checkpoint,
        resume_existing=resume_existing,
    )
    print(f"Trained actions: {', '.join(ACTIONS)}; checkpoint: {output_path}")
    print(f"Train/validation samples: {result['train_sample_count']}/{result['validation_sample_count']}")
    print(
        f"Best validation: accuracy={result.get('best_validation_accuracy', 0):.3f} "
        f"macro_f1={result.get('best_validation_macro_f1', 0):.3f} "
        f"({'improved' if result.get('improved', True) else 'kept previous best'})"
    )


def command_play(
    config: dict[str, Any],
    model_path: str | Path | None,
    execute: bool,
    device_name: str | None,
    backend: str | None = None,
    precision: str | None = None,
    allow_observation_mismatch: bool = False,
) -> None:
    resolved_model = _resolve_play_model(config, model_path)
    settings = _section(config, "play")
    ov_settings = _section(config, "play").get("openvino", {})
    if not isinstance(ov_settings, dict):
        ov_settings = {}
    backend = str(backend or settings.get("backend", "torch")).casefold()
    precision = str(precision or ov_settings.get("precision", "int8")).casefold()
    allow_observation_mismatch = bool(
        allow_observation_mismatch or settings.get("allow_observation_mismatch", False)
    )
    if backend not in {"torch", "openvino"}:
        raise ValueError("play backend must be 'torch' or 'openvino'")
    if precision not in {"fp32", "int8"}:
        raise ValueError("OpenVINO precision must be 'fp32' or 'int8'")
    ov_dir = Path(str(ov_settings.get("dir", "artifacts/openvino")))
    capture, control = _devices(config)
    capture.connect()
    if control is not capture:
        control.connect()
    print(f"Using model: {resolved_model}")
    print(f"Inference backend: {backend}" + (f" ({precision})" if backend == "openvino" else ""))
    print(f"Connected; display={capture.screen_size()[0]}x{capture.screen_size()[1]}")
    _auto_focus_game(config, "inference")
    actions = _section(config, "actions")
    region, excludes = _regions(config)
    run_policy(
        device=control,
        capture_device=capture,
        model_path=resolved_model,
        target_window_title=_target_title(config),
        capture_region=region,
        exclude_regions=excludes,
        action_settings=actions,
        interval_ms=int(settings.get("interval_ms", 40)),
        confidence_threshold=float(settings.get("confidence_threshold", 0.5)),
        cooldown_ms=int(settings.get("cooldown_ms", 450)),
        repeat_after_ms=int(settings.get("repeat_after_ms", 950)),
        execute=execute,
        require_foreground=bool(settings.get("require_foreground", True)),
        device_name=device_name,
        capture_contract=_capture_contract(region, excludes),
        observation_source=str(_section(config, "device").get("screenshot", "adb")),
        allow_observation_mismatch=allow_observation_mismatch,
        backend=backend,
        openvino_dir=ov_dir,
        openvino_precision=precision,
        openvino_device=str(ov_settings.get("device", "CPU")),
        openvino_threads=int(ov_settings.get("threads", 0)),
        openvino_streams=int(ov_settings.get("num_streams", 1)),
    )
    if backend == "openvino":
        # Same OpenVINO non-daemon-thread issue as export; finalize logs above first.
        sys.stdout.flush()
        os._exit(0)


def command_export_openvino(
    config: dict[str, Any],
    checkpoint: str | Path | None,
    precision: str,
    output: str | Path | None,
    calibration_samples: int,
) -> None:
    from parkour_ai.ov_export import export_openvino

    resolved = _resolve_play_model(config, checkpoint)
    ov_settings = _section(config, "play").get("openvino", {})
    if not isinstance(ov_settings, dict):
        ov_settings = {}
    output_dir = Path(str(output or ov_settings.get("dir", "artifacts/openvino")))
    print(f"Exporting {resolved} -> {output_dir} (precision={precision})")
    deployment = export_openvino(
        resolved,
        output_dir,
        precision=precision,
        data_root=_section(config, "paths").get("data", "data"),
        calibration_samples=calibration_samples,
    )
    print(json.dumps(deployment, ensure_ascii=False, indent=2))
    print(f"OpenVINO export complete: {output_dir}")
    # OpenVINO keeps non-daemon worker threads alive; exit explicitly so the
    # UI sees the export process finish instead of lingering as RUNNING.
    sys.stdout.flush()
    os._exit(0)


def command_review(
    config: dict[str, Any], session_argument: str | None = None, timeline: bool = False
) -> None:
    settings = _section(config, "collector")
    data_root = Path(_section(config, "paths").get("data", "data"))
    if session_argument is None:
        if timeline:
            raise ValueError("--timeline 需要同时指定 --session；不传 session 时默认打开逐条审核的会话选择器。")
        from parkour_ai.review import open_session_picker

        open_session_picker(
            data_root,
            pre_seconds=float(settings.get("collision_lookback_seconds", 6.0)),
            post_seconds=float(settings.get("collision_post_roll_seconds", 3.0)),
        )
        return

    candidate = Path(session_argument)
    if not candidate.is_absolute() and not candidate.exists():
        candidate = data_root / "sessions" / session_argument
    if not candidate.is_dir():
        raise FileNotFoundError(f"Collection session not found: {candidate}")
    if timeline:
        from parkour_ai.review import open_timeline_review

        open_timeline_review(
            candidate,
            pre_seconds=float(settings.get("collision_lookback_seconds", 6.0)),
            post_seconds=float(settings.get("collision_post_roll_seconds", 3.0)),
        )
    else:
        from parkour_ai.review import open_session_review

        open_session_review(candidate)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parkour-ai", description="MuMu visual behavior-cloning prototype")
    parser.add_argument("--config", default="config.yaml", help="YAML settings file (default: config.yaml)")
    subparsers = parser.add_subparsers(dest="command", required=False)
    subparsers.add_parser("check", help="check ADB, foreground window, and screenshot without game input")
    subparsers.add_parser("collect", help="collect foreground keyboard demonstrations")
    review = subparsers.add_parser("review", help="review one card at a time and keep/delete wrong data")
    review.add_argument(
        "--session",
        default=None,
        help="optional session ID/path; omit to choose a session in the UI",
    )
    review.add_argument("--timeline", action="store_true", help="open the advanced frame timeline/collision view")
    train = subparsers.add_parser(
        "train", help="train and update the default best checkpoint (auto-resumes from it)"
    )
    train.add_argument("--device", choices=("cpu", "cuda"), default=None, help="training device (default: auto)")
    train.add_argument(
        "--fresh",
        action="store_true",
        help="ignore the existing best checkpoint and train from pretrained weights",
    )
    play = subparsers.add_parser("play", help="run inference (dry-run unless --execute is supplied)")
    play.add_argument(
        "--model",
        default=None,
        help="checkpoint path (default: training.output, the auto-saved best model)",
    )
    play.add_argument("--execute", action="store_true", help="send actions to the selected Android emulator")
    play.add_argument("--device", choices=("cpu", "cuda"), default=None, help="torch inference device (default: auto)")
    play.add_argument(
        "--backend",
        choices=("torch", "openvino"),
        default=None,
        help="inference runtime (default: play.backend)",
    )
    play.add_argument(
        "--precision",
        choices=("fp32", "int8"),
        default=None,
        help="OpenVINO IR precision (default: play.openvino.precision)",
    )
    play.add_argument(
        "--allow-observation-mismatch",
        action="store_true",
        help="run even if screenshot provider differs from the checkpoint's training source",
    )
    export = subparsers.add_parser("export-openvino", help="export best.pt to FP32/INT8 OpenVINO IR")
    export.add_argument("--checkpoint", default=None, help="checkpoint path (default: play.model)")
    export.add_argument("--precision", choices=("fp32", "int8", "both"), default="both")
    export.add_argument("--output", default=None, help="IR output directory (default: play.openvino.dir)")
    export.add_argument("--calibration-samples", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command is None:
            from parkour_ai.ui import run_ui

            run_ui(args.config)
        elif args.command == "check":
            command_check(config)
        elif args.command == "collect":
            command_collect(config)
        elif args.command == "review":
            command_review(config, args.session, args.timeline)
        elif args.command == "train":
            command_train(config, args.device, args.fresh)
        elif args.command == "play":
            command_play(
                config,
                args.model,
                args.execute,
                args.device,
                backend=args.backend,
                precision=args.precision,
                allow_observation_mismatch=args.allow_observation_mismatch,
            )
        elif args.command == "export-openvino":
            command_export_openvino(
                config,
                args.checkpoint,
                args.precision,
                args.output,
                args.calibration_samples,
            )
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.command in {"play", "export-openvino"}:
            # These commands may have initialized OpenVINO worker threads; a normal
            # return can leave the subprocess alive forever.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(2)
        return 2
