"""Collect gameplay action demonstrations, automatic no-op labels, and a review timeline."""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import Image

from parkour_ai.device.adb import AdbDevice
from parkour_ai.preprocess import crop_game_view
from parkour_ai.review import active_exclusions, add_exclusion, append_jsonl, cancel_exclusion
from parkour_ai.window import is_target_window_focused


@dataclass(frozen=True)
class BufferedFrame:
    captured_ns: int
    image: Image.Image
    frame_id: int = 0
    capture_mode: str = "buffered"
    capture_finished_ns: int | None = None


class DemonstrationCollector:
    """Collect button-down action labels and infer idle labels from key inactivity."""

    def __init__(
        self,
        device: AdbDevice,
        data_root: str | Path,
        action_keys: dict[str, str],
        target_window_title: str,
        interval_ms: int = 40,
        ring_buffer_seconds: float = 2.0,
        max_frame_age_ms: int = 80,
        capture_region: list[int] | tuple[int, int, int, int] | None = None,
        exclude_regions: list[list[int]] | tuple[tuple[int, int, int, int], ...] = (),
        nothing_sample_interval_ms: int = 350,
        idle_grace_ms: int = 180,
        review_frame_interval_ms: int = 200,
        review_max_dimension: int = 640,
        review_jpeg_quality: int = 75,
        collision_lookback_seconds: float = 6.0,
        collision_post_roll_seconds: float = 3.0,
        collision_undo_window_seconds: float = 15.0,
        collision_key: str = "f9",
        collision_undo_key: str = "f10",
        undo_key: str = "f11",
        capture_source: str = "adb",
        focus_check: Callable[[str], bool] = is_target_window_focused,
        screenshot_source: Callable[[], Image.Image] | None = None,
    ) -> None:
        if interval_ms < 30 or nothing_sample_interval_ms < interval_ms:
            raise ValueError("nothing_sample_interval_ms must be >= interval_ms >= 30")
        if ring_buffer_seconds <= 0 or max_frame_age_ms <= 0:
            raise ValueError("buffer duration and maximum frame age must be positive")
        if idle_grace_ms < 0 or review_frame_interval_ms < 50:
            raise ValueError("idle grace must be nonnegative and review interval >= 50 ms")
        if review_max_dimension < 160 or not 30 <= review_jpeg_quality <= 95:
            raise ValueError("review image dimension must be >= 160 and JPEG quality in [30, 95]")
        if collision_lookback_seconds <= 0 or collision_post_roll_seconds < 0 or collision_undo_window_seconds <= 0:
            raise ValueError("collision lookback/undo must be positive and post-roll nonnegative")

        normalized: dict[str, str] = {}
        ignored_nothing_keys = []
        for key, action in action_keys.items():
            normalized_key = key.strip().casefold()
            if action == "nothing":
                ignored_nothing_keys.append(normalized_key)
                continue
            if not normalized_key or action not in {"left", "right", "jump", "slide"}:
                raise ValueError(f"Invalid gameplay keyboard mapping: {key!r} -> {action!r}")
            if normalized_key in normalized:
                raise ValueError(f"Duplicate keyboard key mapping: {key!r}")
            normalized[normalized_key] = action
        self.collision_key = collision_key.casefold()
        self.collision_undo_key = collision_undo_key.casefold()
        self.undo_key = undo_key.casefold()
        reserved = {"space", "esc", self.collision_key, self.collision_undo_key, self.undo_key}
        if len(reserved) != 5 or reserved.intersection(normalized):
            raise ValueError("collector hotkeys must be distinct and not overlap gameplay action keys")

        self.device = device
        self.data_root = Path(data_root)
        self.action_keys = normalized
        self.ignored_nothing_keys = ignored_nothing_keys
        self.target_window_title = target_window_title
        self.interval_seconds = interval_ms / 1000.0
        self.max_buffer_ns = int(ring_buffer_seconds * 1_000_000_000)
        self.max_frame_age_ns = int(max_frame_age_ms * 1_000_000)
        self.capture_region = tuple(capture_region) if capture_region else None
        self.exclude_regions = tuple(tuple(region) for region in exclude_regions)
        self.nothing_interval_ns = int(nothing_sample_interval_ms * 1_000_000)
        self.idle_grace_ns = int(idle_grace_ms * 1_000_000)
        self.review_interval_ns = int(review_frame_interval_ms * 1_000_000)
        self.review_max_dimension = review_max_dimension
        self.review_jpeg_quality = review_jpeg_quality
        self.collision_lookback_ns = int(collision_lookback_seconds * 1_000_000_000)
        self.collision_post_roll_ns = int(collision_post_roll_seconds * 1_000_000_000)
        self.collision_undo_window_ns = int(collision_undo_window_seconds * 1_000_000_000)
        self.capture_source = str(capture_source)
        self.focus_check = focus_check
        self.screenshot_source = screenshot_source or device.screenshot

        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
        self.session_dir = self.data_root / "sessions" / self.session_id
        self.frames_dir = self.session_dir / "frames"
        self.review_frames_dir = self.session_dir / "review_frames"
        self.manifest_path = self.session_dir / "manifest.jsonl"
        self.timeline_path = self.session_dir / "timeline.jsonl"
        self.frames: deque[BufferedFrame] = deque()
        self.frames_lock = threading.Lock()
        self.state_lock = threading.RLock()
        self.manifest_lock = threading.Lock()
        self.timeline_lock = threading.Lock()
        self.listener = None
        self.capture_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.paused = threading.Event()
        self.error: Exception | None = None
        self.written_count = 0
        self.pressed_keys: set[str] = set()
        self.active_action_keys: set[str] = set()
        self.last_action_transition_ns = time.monotonic_ns()
        self.last_game_action_ns = 0
        self.last_nothing_sample_ns = 0
        self.last_idle_sample_frame_id: int | None = None
        self.next_capture_frame_id = 0
        self.next_review_frame_id = 0
        self.last_review_frame_ns = 0
        self.session_started_ns = 0

    @staticmethod
    def _normalize_key(key: object) -> str | None:
        try:
            value = key.char  # type: ignore[attr-defined]
        except AttributeError:
            value = getattr(key, "name", None)
        return str(value).casefold() if value is not None else None

    def _allocate_capture_frame_id(self) -> int:
        with self.state_lock:
            frame_id = self.next_capture_frame_id
            self.next_capture_frame_id += 1
            return frame_id

    def _append_buffer_frame(self, frame: BufferedFrame) -> None:
        with self.frames_lock:
            buffered = list(self.frames)
            buffered.append(frame)
            buffered.sort(key=lambda item: (item.captured_ns, item.frame_id))
            newest_ns = buffered[-1].captured_ns
            cutoff_ns = newest_ns - self.max_buffer_ns
            self.frames = deque(item for item in buffered if item.captured_ns >= cutoff_ns)

    def _persist_review_frame(
        self, raw_image: Image.Image, captured_ns: int, held_actions: list[str] | None = None
    ) -> int:
        image = raw_image.convert("RGB")
        scale = min(1.0, self.review_max_dimension / max(image.width, image.height))
        if scale < 1.0:
            image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
        if held_actions is None:
            with self.state_lock:
                held_actions = sorted(self.active_action_keys)
        self.review_frames_dir.mkdir(parents=True, exist_ok=True)
        with self.timeline_lock:
            frame_id = self.next_review_frame_id
            relative_path = f"review_frames/{frame_id:08d}.jpg"
            image_path = self.session_dir / relative_path
            image.save(image_path, format="JPEG", quality=self.review_jpeg_quality, optimize=True)
            record = {
                "schema_version": 1,
                "type": "frame",
                "frame_id": frame_id,
                "image": relative_path,
            "frame_captured_ns": captured_ns,
            "utc_time": datetime.now(timezone.utc).isoformat(),
            "capture_source": self.capture_source,
            "held_actions": held_actions,
                "width": image.width,
                "height": image.height,
            }
            try:
                with self.timeline_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                self.next_review_frame_id += 1
                self.last_review_frame_ns = max(self.last_review_frame_ns, captured_ns)
            except Exception:
                image_path.unlink(missing_ok=True)
                raise
        return frame_id

    def _review_frame_due(self, captured_ns: int) -> bool:
        with self.timeline_lock:
            return captured_ns - self.last_review_frame_ns >= self.review_interval_ns

    def _capture_loop(self) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                self._consume_undo_request()
                if not self.paused.is_set() and self.focus_check(self.target_window_title):
                    # Timestamp the content at capture start: PrintWindow returns a
                    # snapshot taken at/after this point, not after its completion.
                    capture_started_ns = time.monotonic_ns()
                    raw_image = self.screenshot_source().convert("RGB")
                    capture_finished_ns = time.monotonic_ns()
                    frame_id = self._allocate_capture_frame_id()
                    if self._review_frame_due(capture_started_ns):
                        self._persist_review_frame(raw_image, capture_started_ns)
                    prepared = crop_game_view(raw_image, self.capture_region, self.exclude_regions)
                    frame = BufferedFrame(
                        capture_started_ns,
                        prepared.copy(),
                        frame_id,
                        capture_finished_ns=capture_finished_ns,
                    )
                    self._append_buffer_frame(frame)
                    self._maybe_record_nothing(frame)
            except Exception as exc:
                self.error = exc
                self.stop_event.set()
                return
            self.stop_event.wait(max(0.0, self.interval_seconds - (time.monotonic() - started)))

    def _latest_frame(self, event_ns: int, after_ns: int = 0) -> BufferedFrame | None:
        with self.frames_lock:
            frame = next(
                (item for item in reversed(self.frames) if after_ns < item.captured_ns <= event_ns),
                None,
            )
            return (
                BufferedFrame(
                    frame.captured_ns,
                    frame.image.copy(),
                    frame.frame_id,
                    frame.capture_mode,
                    frame.capture_finished_ns,
                )
                if frame
                else None
            )

    def _write_sample(
        self,
        frame: BufferedFrame,
        action: str,
        key: str,
        source: str,
        event_ns: int,
        *,
        allow_stale: bool = False,
        capture_mode: str | None = None,
    ) -> bool:
        frame_offset_ns = event_ns - frame.captured_ns
        frame_age_ns = max(0, frame_offset_ns)
        # A small negative offset means the fallback image was captured just
        # after the key event; it is still stored, but the signed offset makes
        # that visible for later filtering.
        frame_fresh = frame_offset_ns <= self.max_frame_age_ns
        if not frame_fresh and not allow_stale:
            return False
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        image_name = f"{uuid.uuid4().hex}.png"
        image_path = self.frames_dir / image_name
        with self.manifest_lock:
            frame.image.save(image_path, format="PNG")
            record = {
                "image": f"frames/{image_name}",
                "action": action,
                "key": key,
                "label_source": source,
                "session_id": self.session_id,
                "utc_time": datetime.now(timezone.utc).isoformat(),
                "monotonic_ns": event_ns,
                "frame_captured_ns": frame.captured_ns,
                "frame_capture_finished_ns": frame.capture_finished_ns,
                "capture_latency_ms": (
                    round((frame.capture_finished_ns - frame.captured_ns) / 1_000_000, 3)
                    if frame.capture_finished_ns is not None
                    else None
                ),
                "frame_id": frame.frame_id,
                "frame_age_ms": round(frame_age_ns / 1_000_000, 3),
                "frame_offset_ms": round(frame_offset_ns / 1_000_000, 3),
                "frame_fresh": frame_fresh,
                "capture_mode": capture_mode or frame.capture_mode,
                "capture_source": self.capture_source,
                "width": frame.image.width,
                "height": frame.image.height,
                "crop_contract": {
                    "capture_region": list(self.capture_region) if self.capture_region else None,
                    "exclude_regions": [list(region) for region in self.exclude_regions],
                    "version": 1,
                },
            }
            try:
                with self.manifest_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                self.written_count += 1
                self.last_idle_sample_frame_id = frame.frame_id if source == "idle" else None
            except Exception:
                image_path.unlink(missing_ok=True)
                raise
        return True

    def remove_latest_sample(self) -> dict | None:
        """Delete the most recently written sample card (manifest line + PNG)."""
        with self.manifest_lock:
            if not self.manifest_path.is_file():
                return None
            text = self.manifest_path.read_text(encoding="utf-8")
            lines = [line for line in text.splitlines() if line.strip()]
            if not lines:
                return None
            try:
                record = json.loads(lines[-1])
            except json.JSONDecodeError:
                return None
            lines = lines[:-1]
            temporary = self.manifest_path.with_suffix(".tmp")
            temporary.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
            temporary.replace(self.manifest_path)
            image = record.get("image")
            if image:
                (self.session_dir / str(image)).unlink(missing_ok=True)
            # Promotion rewrites an existing idle line, so derive the count from the manifest.
            self.written_count = len(lines)
            if self.last_idle_sample_frame_id == record.get("frame_id"):
                self.last_idle_sample_frame_id = None
            return record

    def _consume_undo_request(self) -> None:
        request_path = self.data_root / ".collector_undo_request"
        if not request_path.is_file():
            return
        request_path.unlink(missing_ok=True)
        record = self.remove_latest_sample()
        if record is None:
            print(f"\n[{time.strftime('%H:%M:%S')}] UNDO: no sample to remove", flush=True)
            return
        print(
            f"\n[{time.strftime('%H:%M:%S')}] UNDO removed action={record.get('action')} "
            f"key={str(record.get('key', '')).upper()} frame={record.get('frame_id')}",
            flush=True,
        )

    def _capture_pre_action_frame(self, event_ns: int, action_key: str) -> BufferedFrame:
        """Take a synchronous fallback; its signed offset marks post-key capture."""
        capture_started_ns = time.monotonic_ns()
        raw_image = self.screenshot_source().convert("RGB")
        capture_finished_ns = time.monotonic_ns()
        prepared = crop_game_view(raw_image, self.capture_region, self.exclude_regions)
        with self.state_lock:
            frame_id = self.next_capture_frame_id
            self.next_capture_frame_id += 1
        frame = BufferedFrame(
            capture_started_ns,
            prepared.copy(),
            frame_id,
            "synchronous_pre_action",
            capture_finished_ns,
        )
        with self.state_lock:
            held = sorted(self.active_action_keys)
        self._persist_review_frame(raw_image, capture_started_ns, held_actions=held)
        self._append_buffer_frame(frame)
        return frame

    def _promote_idle_sample(self, frame: BufferedFrame, key: str, action: str, event_ns: int) -> bool:
        """If an action follows an idle sample on the same screen, replace its label instead of duplicating it."""
        with self.manifest_lock:
            if self.last_idle_sample_frame_id != frame.frame_id or not self.manifest_path.is_file():
                return False
            lines = self.manifest_path.read_text(encoding="utf-8").splitlines()
            if not lines:
                self.last_idle_sample_frame_id = None
                return False
            try:
                record = json.loads(lines[-1])
            except json.JSONDecodeError:
                self.last_idle_sample_frame_id = None
                return False
            if record.get("frame_id") != frame.frame_id or record.get("label_source") != "idle":
                self.last_idle_sample_frame_id = None
                return False
            record.update(
                {
                    "action": action,
                    "key": key,
                    "label_source": "keyboard",
                    "monotonic_ns": event_ns,
                    "frame_age_ms": round(max(0, event_ns - frame.captured_ns) / 1_000_000, 3),
                    "frame_offset_ms": round((event_ns - frame.captured_ns) / 1_000_000, 3),
                    "promoted_from_idle": True,
                }
            )
            lines[-1] = json.dumps(record, ensure_ascii=False)
            temporary = self.manifest_path.with_suffix(".tmp")
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            temporary.replace(self.manifest_path)
            self.last_idle_sample_frame_id = None
            return True

    def _record_action(
        self,
        key: str,
        action: str,
        event_ns: int | None = None,
        previous_action_ns: int | None = None,
    ) -> bool:
        if self.paused.is_set() or not self.focus_check(self.target_window_title):
            return False
        timestamp_ns = event_ns if event_ns is not None else time.monotonic_ns()
        after_ns = self.last_game_action_ns if previous_action_ns is None else previous_action_ns
        frame = self._latest_frame(timestamp_ns, after_ns=after_ns)
        if frame is not None and timestamp_ns - frame.captured_ns <= self.max_frame_age_ns:
            if self._promote_idle_sample(frame, key, action, timestamp_ns):
                return True
        if frame is None or timestamp_ns - frame.captured_ns > self.max_frame_age_ns:
            try:
                frame = self._capture_pre_action_frame(timestamp_ns, key)
            except Exception as exc:
                if frame is None:
                    raise RuntimeError(f"Could not capture a screen for the {key.upper()} action") from exc
                # Preserve the operation with an explicit stale marker rather than silently dropping it.
                print(f"\nWarning: recording {key.upper()} with stale pre-action frame")
                return self._write_sample(
                    frame, action, key, "keyboard", timestamp_ns,
                    allow_stale=True, capture_mode="stale_buffer_fallback",
                )
        return self._write_sample(frame, action, key, "keyboard", timestamp_ns)

    def _maybe_record_nothing(self, frame: BufferedFrame) -> bool:
        """Sample idle decisions at a controlled cadence, not once per video frame."""
        if self.paused.is_set() or not self.focus_check(self.target_window_title):
            return False
        with self.state_lock:
            if self.active_action_keys:
                return False
            if frame.captured_ns - self.last_action_transition_ns < self.idle_grace_ns:
                return False
            if frame.captured_ns - self.last_nothing_sample_ns < self.nothing_interval_ns:
                return False
            # A button press after the captured image makes that image an action pre-frame, not an idle frame.
            if self.last_action_transition_ns > frame.captured_ns:
                return False
            if self.paused.is_set() or not self.focus_check(self.target_window_title):
                return False
            written = self._write_sample(frame, "nothing", "auto", "idle", frame.captured_ns)
            if written:
                self.last_nothing_sample_ns = frame.captured_ns
            return written

    def _append_collision_interval(self, marker_ns: int) -> dict:
        start_ns = max(self.session_started_ns, marker_ns - self.collision_lookback_ns)
        end_ns = marker_ns + self.collision_post_roll_ns
        record = add_exclusion(
            self.session_dir,
            start_ns,
            end_ns,
            source="collision_hotkey",
            reason="collision",
            marker_ns=marker_ns,
        )
        return record

    def mark_collision(self, marker_ns: int | None = None) -> dict | None:
        if not self.focus_check(self.target_window_title):
            return None
        timestamp = marker_ns if marker_ns is not None else time.monotonic_ns()
        event = self._append_collision_interval(timestamp)
        print(
            f"\nCollision marked at {timestamp}; suggested exclusion "
            f"[{event['start_ns']}, {event['end_ns']}). Review after collection to refine."
        )
        return event

    def cancel_latest_collision(self, now_ns: int | None = None) -> bool:
        now = now_ns if now_ns is not None else time.monotonic_ns()
        collisions = [
            item for item in active_exclusions(self.session_dir)
            if item.get("source") == "collision_hotkey" and item.get("marker_ns") is not None
        ]
        if not collisions:
            return False
        latest = collisions[-1]
        if now - int(latest["created_ns"]) > self.collision_undo_window_ns:
            print("\nCollision undo window expired; cancel it later in review.")
            return False
        cancelled = cancel_exclusion(self.session_dir, str(latest["event_id"]))
        if cancelled:
            print(f"\nCancelled collision mark {latest['event_id']}; original frames were retained.")
        return cancelled

    def _on_press(self, key: object) -> bool | None:
        try:
            from pynput import keyboard
        except ImportError as exc:
            self.error = RuntimeError("Install keyboard-listener dependency: pip install pynput")
            self.stop_event.set()
            return False
        normalized = self._normalize_key(key)
        if normalized is None:
            return None
        # Esc is a process-control key, so it must work even after focus leaves MuMu.
        if key == keyboard.Key.esc or normalized == "esc":
            print("\nStopping collection…")
            self.stop_event.set()
            return False
        if not self.focus_check(self.target_window_title):
            return None
        now_ns = time.monotonic_ns()
        action = self.action_keys.get(normalized)
        with self.state_lock:
            if normalized in self.pressed_keys:
                return None
            self.pressed_keys.add(normalized)
            previous_action_ns = self.last_game_action_ns
            if action is not None:
                self.active_action_keys.add(normalized)
                self.last_action_transition_ns = now_ns
                self.last_game_action_ns = now_ns

        if key == keyboard.Key.space:
            self.paused.set() if not self.paused.is_set() else self.paused.clear()
            print("\nCollection paused" if self.paused.is_set() else "\nCollection resumed")
            return None
        if normalized == self.collision_key:
            self.mark_collision(now_ns)
            return None
        if normalized == self.collision_undo_key:
            self.cancel_latest_collision(now_ns)
            return None
        if normalized == self.undo_key:
            record = self.remove_latest_sample()
            if record is None:
                print(f"\n[{time.strftime('%H:%M:%S')}] UNDO: no sample to remove", flush=True)
            else:
                print(
                    f"\n[{time.strftime('%H:%M:%S')}] UNDO removed action={record.get('action')} "
                    f"key={str(record.get('key', '')).upper()} frame={record.get('frame_id')}",
                    flush=True,
                )
            return None

        if action is not None:
            if self.paused.is_set():
                print(
                    f"[{time.strftime('%H:%M:%S')}] IGNORED {normalized.upper()} ({action}): collection paused",
                    flush=True,
                )
                return None
            try:
                recorded = self._record_action(normalized, action, now_ns, previous_action_ns)
            except Exception as exc:
                self.error = RuntimeError(f"Failed to capture the pre-action screen for {normalized.upper()}: {exc}")
                self.stop_event.set()
                print(f"\n{self.error}")
                return False
            if recorded:
                print(
                    f"[{time.strftime('%H:%M:%S')}] RECORDED #{self.written_count} "
                    f"key={normalized.upper()} action={action}",
                    flush=True,
                )
            elif self.focus_check(self.target_window_title) and not self.paused.is_set():
                self.error = RuntimeError(f"No pre-action sample was saved for {normalized.upper()}; collection stopped.")
                self.stop_event.set()
                print(f"\n{self.error}")
                return False
        return None

    def _on_release(self, key: object) -> None:
        normalized = self._normalize_key(key)
        if normalized is None:
            return
        now_ns = time.monotonic_ns()
        with self.state_lock:
            self.pressed_keys.discard(normalized)
            if normalized in self.action_keys:
                self.active_action_keys.discard(normalized)
                self.last_action_transition_ns = now_ns

    def startup_prompt(self) -> str:
        action_keys = ", ".join(f"{key.upper()}={action}" for key, action in sorted(self.action_keys.items())) or "no gameplay keys mapped"
        return (
            f"Focus MuMu to collect. {action_keys}; no held action key automatically records nothing. "
            f"Space pauses; {self.collision_key.upper()} marks collision; "
            f"{self.collision_undo_key.upper()} cancels the latest mark; "
            f"{self.undo_key.upper()} removes the latest sample; Esc exits globally."
        )

    def run(self) -> Path:
        try:
            from pynput import keyboard
        except ImportError as exc:
            raise RuntimeError("Install dependencies with: pip install -e .") from exc
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self.session_started_ns = time.monotonic_ns()
        # Drop stale UI undo requests from a previous run.
        (self.data_root / ".collector_undo_request").unlink(missing_ok=True)
        print(f"Session: {self.session_dir}")
        print(f"Runtime Python: {sys.executable}")
        print(f"Collector source: {Path(__file__).resolve()}")
        print(self.startup_prompt())
        if self.ignored_nothing_keys:
            print(f"Ignoring deprecated manual nothing keys: {', '.join(self.ignored_nothing_keys)}")
        self.capture_thread = threading.Thread(target=self._capture_loop, name="parkour-capture", daemon=True)
        self.capture_thread.start()
        self.listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self.listener.start()
        try:
            self.listener.wait()
            while not self.stop_event.wait(0.1):
                if self.error:
                    raise RuntimeError(f"Collection failed: {self.error}") from self.error
                if self.listener is not None and not self.listener.is_alive():
                    try:
                        self.listener.join()
                    except Exception as exc:
                        self.error = exc
                    if self.error:
                        raise RuntimeError(f"Keyboard listener failed: {self.error}") from self.error
                    if not self.stop_event.is_set():
                        raise RuntimeError("Keyboard listener stopped unexpectedly; collection was stopped.")
                    break
        except KeyboardInterrupt:
            self.stop_event.set()
        finally:
            self.stop_event.set()
            try:
                if self.listener is not None:
                    self.listener.stop()
                    try:
                        self.listener.join(timeout=2)
                    except Exception as exc:
                        if self.error is None:
                            self.error = exc
            finally:
                if self.capture_thread is not None:
                    self.capture_thread.join(timeout=3)
        if self.error:
            raise RuntimeError(f"Collection failed: {self.error}") from self.error
        print(f"\nSaved {self.written_count} labeled samples; review timeline has {self.next_review_frame_id} frames.")
        print(f"Run `parkour-ai --config config.yaml review --session {self.session_dir}` to inspect and curate collisions.")
        return self.session_dir
