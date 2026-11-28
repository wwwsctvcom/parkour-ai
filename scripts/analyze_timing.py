"""Report action-frame timing quality from collected manifests."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze key/frame timing quality")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    ages: list[float] = []
    latencies: list[float] = []
    offsets: list[float] = []
    by_action: dict[str, list[float]] = {}
    modes: dict[str, int] = {}
    negative_offsets = 0
    sessions = 0
    for manifest in sorted(Path(args.data).glob("sessions/*/manifest.jsonl")):
        sessions += 1
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("label_source") != "keyboard":
                continue
            age = float(record.get("frame_age_ms", 0.0))
            ages.append(age)
            by_action.setdefault(str(record.get("action")), []).append(age)
            mode = str(record.get("capture_mode", "?"))
            modes[mode] = modes.get(mode, 0) + 1
            latency = record.get("capture_latency_ms")
            if latency is not None:
                latencies.append(float(latency))
            offset = record.get("frame_offset_ms")
            if offset is not None:
                offsets.append(float(offset))
                if float(offset) < 0:
                    negative_offsets += 1
    print(f"sessions={sessions} keyboard_samples={len(ages)}")
    if not ages:
        return 1
    print(
        f"frame age: mean={statistics.mean(ages):.1f}ms median={statistics.median(ages):.1f}ms "
        f"p90={_percentile(ages, 0.90):.1f}ms max={max(ages):.1f}ms"
    )
    if latencies:
        print(
            f"capture latency: mean={statistics.mean(latencies):.1f}ms "
            f"p90={_percentile(latencies, 0.90):.1f}ms max={max(latencies):.1f}ms"
        )
    if offsets:
        print(f"signed frame offsets: negative(post-key fallback)={negative_offsets}")
    print("by action:")
    for action in ("left", "right", "jump", "slide"):
        values = by_action.get(action, [])
        if values:
            print(
                f"  {action:<6} n={len(values):3d} mean={statistics.mean(values):5.1f}ms "
                f"median={statistics.median(values):5.1f}ms p90={_percentile(values, 0.90):5.1f}ms"
            )
    buckets = {
        "0-20ms": sum(1 for value in ages if 0 <= value < 20),
        "20-40ms": sum(1 for value in ages if 20 <= value < 40),
        "40-60ms": sum(1 for value in ages if 40 <= value < 60),
        "60-80ms": sum(1 for value in ages if 60 <= value < 80),
        "80ms+": sum(1 for value in ages if value >= 80),
    }
    print("age buckets:", buckets)
    print("capture modes:", modes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
