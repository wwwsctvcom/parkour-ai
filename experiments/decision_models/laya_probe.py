"""Probe Laya as a typed decision policy on a live MuMu game window."""

from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Laya live decision probe")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--interval-ms", type=int, default=1000)
    parser.add_argument("--device", default=None, help="Laya device: cpu, cuda, mps, ...")
    parser.add_argument("--model", default=None, help="optional Laya model id/path")
    parser.add_argument("--execute", action="store_true", help="send the selected action to the game")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = run until Ctrl+C")
    args = parser.parse_args()

    try:
        import laya
    except ImportError:
        print("Laya is not installed in this environment.")
        print("Install the experiment dependencies, for example:")
        print(r"  uv venv .venv-laya --python 3.12")
        print(r"  uv pip install --python .venv-laya\Scripts\python.exe -r experiments\decision_models\requirements.txt")
        return 2

    config = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    capture, control = create_device(config)
    capture.connect()
    if control is not capture:
        control.connect()
    focus_window(str(config.get("game", {}).get("target_window_title", "MuMu")))
    agent = laya.Agent(args.model, device=args.device) if args.model else laya.Agent(device=args.device)
    print("Laya agent loaded. Dry-run unless --execute is supplied.", flush=True)
    interval = max(0.05, args.interval_ms / 1000)
    frame = 0
    try:
        while True:
            started = time.perf_counter()
            image = capture.screenshot().convert("RGB")
            out = agent.predict(image=image, questions=QUESTIONS)
            answer = out["answers"]["action"]
            action = str(answer["choice"])
            probabilities = answer.get("probabilities", {})
            latency = (time.perf_counter() - started) * 1000
            print(
                f"\rFRAME {frame:04d} action={action:<7} "
                f"confidence={float(answer.get('answer_confidence') or answer.get('confidence') or 0):.3f} "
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
        close = getattr(control, "close", None)
        if callable(close):
            close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
