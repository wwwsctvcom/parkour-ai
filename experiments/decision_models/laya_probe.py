"""Probe Laya's local image reader as a typed decision policy on a live MuMu window.

Laya's default text checkpoint does not accept images.  Image input goes through
``vegaml``, the local 0.8B universal reader: ``laya.Agent(vegaml=True)``.
No API key or network decision service is used after the model is downloaded.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from parkour_ai.cli import load_config  # noqa: E402
from parkour_ai.device import create_device  # noqa: E402
from parkour_ai.window import focus_window  # noqa: E402

QUESTIONS = {
    "action": {
        "type": "choice",
        "instructions": (
            "Choose the single best immediate action for the player right now. "
            "Use the visible lanes, obstacles, coins and character position. "
            "Prefer nothing when no action is needed."
        ),
        "criteria": {
            "left": "move one lane left",
            "right": "move one lane right",
            "jump": "jump over a low obstacle",
            "slide": "slide under a high obstacle",
            "nothing": "stay in the current lane and do nothing",
        },
    }
}


def _configure_vision_dtype(requested: str, use_cuda: bool) -> str:
    """Patch vegaml's lazy vision loader to use half precision on a small GPU.

    ``VegaVision`` defaults to float32 even when the text reader is loaded in half
    precision.  On a 4 GB GTX 1650 the 0.8B reader plus float32 vision weights does
    not fit.  This wrapper only changes the dtype passed to the vision tower; the
    engine keeps its own precision policy.
    """
    if requested == "auto":
        requested = "fp16" if use_cuda else "fp32"
    if requested == "fp32":
        return requested

    import torch
    import vegaml._vision as vision

    dtype = torch.float16 if requested == "fp16" else torch.bfloat16
    original = vision.VegaVision

    class PrecisionVision(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("dtype", dtype)
            super().__init__(*args, **kwargs)

    vision.VegaVision = PrecisionVision
    return requested


def main() -> int:
    parser = argparse.ArgumentParser(description="Laya local image decision probe")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--interval-ms", type=int, default=1000)
    parser.add_argument("--device", default=None, help="Laya device: cuda, cpu, mps, ...")
    parser.add_argument("--model", default=None, help="optional Laya/vega model id or local path")
    parser.add_argument(
        "--vision-dtype",
        choices=("auto", "fp16", "bf16", "fp32"),
        default="auto",
        help="vision-tower precision; auto uses fp16 on CUDA and fp32 on CPU",
    )
    parser.add_argument("--execute", action="store_true", help="send the selected action to the game")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = run until Ctrl+C")
    parser.add_argument("--image", default=None, help="run one decision on a still image, no MuMu capture")
    args = parser.parse_args()

    try:
        import laya
    except ImportError:
        print("Laya is not installed in this environment.")
        print("Install the local vision dependencies, for example:")
        print(r'  uv pip install --python .venv\Scripts\python.exe "laya[vision]>=0.5.10"')
        return 2

    import torch

    device = args.device
    use_cuda = bool(device and device.lower().startswith("cuda")) or (
        device is None and torch.cuda.is_available()
    )
    if use_cuda and "LAYA_CUDA_AMP" not in os.environ:
        # Turing (GTX 1650) has no native bf16.  fp16 also halves the reader weights.
        os.environ["LAYA_CUDA_AMP"] = "fp16"
    vision_dtype = _configure_vision_dtype(args.vision_dtype, use_cuda)

    config = {}
    capture = control = None
    if not args.image:
        config = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
        capture, control = create_device(config)
        capture.connect()
        if control is not capture:
            control.connect()
        focus_window(str(config.get("game", {}).get("target_window_title", "MuMu")))

    print(
        f"Loading Laya vision reader on {device or 'auto'} "
        f"(vision dtype={vision_dtype}); the first run downloads the checkpoint...",
        flush=True,
    )
    if args.model:
        agent = laya.Agent(args.model, vegaml=True, device=device)
    else:
        agent = laya.Agent(vegaml=True, device=device)
    print(
        f"Laya loaded: {agent.model_id} device={agent.device} "
        f"context={agent.context_tokens} tokens. Dry-run unless --execute is supplied.",
        flush=True,
    )

    def decide(image):
        started = time.perf_counter()
        out = agent.predict(image=image, questions=QUESTIONS)
        answer = out["answers"]["action"]
        latency = (time.perf_counter() - started) * 1000
        return answer, latency

    if args.image:
        from PIL import Image

        image = Image.open(args.image).convert("RGB")
        answer, latency = decide(image)
        confidence = answer.get("answer_confidence") or answer.get("confidence") or 0.0
        print(
            f"IMAGE {args.image} action={answer['choice']} "
            f"confidence={float(confidence):.3f} route={answer.get('route', 'auto')} "
            f"latency={latency:.0f}ms probs={answer.get('probabilities', {})}",
            flush=True,
        )
        return 0

    interval = max(0.05, args.interval_ms / 1000)
    frame = 0
    try:
        while True:
            started = time.perf_counter()
            image = capture.screenshot().convert("RGB")
            answer, latency = decide(image)
            action = str(answer["choice"])
            probabilities = answer.get("probabilities", {})
            route = answer.get("route", "auto")
            confidence = answer.get("answer_confidence")
            if confidence is None:
                confidence = answer.get("confidence") or 0.0
            print(
                f"\rFRAME {frame:04d} action={action:<7} "
                f"confidence={float(confidence):.3f} route={route:<6} "
                f"latency={latency:.0f}ms probs={probabilities}",
                flush=True,
            )
            if args.execute and action != "nothing":
                if control.__class__.__name__ == "KeyboardDevice":
                    focus_window(str(config.get("game", {}).get("target_window_title", "MuMu")))
                control.swipe(action, config.get("actions", {}))
            frame += 1
            if args.max_frames and frame >= args.max_frames:
                break
            time.sleep(max(0.0, interval - (time.perf_counter() - started)))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        close = getattr(control, "close", None) if control is not None else None
        if callable(close):
            close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
