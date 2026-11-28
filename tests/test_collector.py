from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from PIL import Image

from parkour_ai.collector import BufferedFrame, DemonstrationCollector


class FakeDevice:
    def screenshot(self) -> Image.Image:
        return Image.new("RGB", (40, 30), (1, 2, 3))


def test_action_records_nearest_prior_frame_and_crop(tmp_path: Path) -> None:
    collector = DemonstrationCollector(
        FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True,
        capture_region=(5, 3, 20, 10), max_frame_age_ms=500,
    )
    collector.session_dir.mkdir(parents=True)
    captured = time.monotonic_ns() + 1
    with collector.frames_lock:
        collector.frames.append(BufferedFrame(captured, Image.new("RGB", (20, 10), (7, 8, 9)), 4))
    assert collector._record_action("a", "left", captured + 1)

    row = json.loads(collector.manifest_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["action"] == "left"
    assert row["key"] == "a"
    assert row["label_source"] == "keyboard"
    assert row["frame_captured_ns"] == captured
    assert row["frame_id"] == 4
    assert row["capture_source"] == "adb"
    assert row["width"] == 20 and row["height"] == 10
    with Image.open(collector.session_dir / row["image"]) as image:
        assert image.size == (20, 10)
        assert image.getpixel((0, 0)) == (7, 8, 9)


def test_manifest_records_capture_latency_and_signed_frame_offset(tmp_path: Path) -> None:
    collector = DemonstrationCollector(
        FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True
    )
    collector.session_dir.mkdir(parents=True)
    event_ns = time.monotonic_ns()
    captured_ns = event_ns + 5_000_000
    finished_ns = captured_ns + 5_000_000
    frame = BufferedFrame(
        captured_ns,
        Image.new("RGB", (20, 10), (7, 8, 9)),
        1,
        "synchronous_pre_action",
        finished_ns,
    )
    assert collector._write_sample(frame, "left", "a", "keyboard", event_ns, allow_stale=True)
    row = json.loads(collector.manifest_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["frame_captured_ns"] == captured_ns
    assert row["frame_capture_finished_ns"] == finished_ns
    assert row["capture_latency_ms"] == 5.0
    assert row["frame_offset_ms"] == -5.0
    assert row["frame_age_ms"] == 0.0


def test_action_does_not_record_when_window_is_not_focused(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: False)
    collector.session_dir.mkdir(parents=True)
    with collector.frames_lock:
        collector.frames.append(BufferedFrame(time.monotonic_ns(), Image.new("RGB", (8, 8))))
    assert not collector._record_action("a", "left")
    assert not collector.manifest_path.exists()


def test_escape_stops_collection_even_when_mumu_is_not_focused(tmp_path: Path) -> None:
    from pynput import keyboard

    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: False)
    collector.paused.set()
    assert collector._on_press(keyboard.Key.esc) is False
    assert collector.stop_event.is_set()


def test_action_and_pause_hotkeys_remain_gated_by_window_focus(tmp_path: Path) -> None:
    from pynput import keyboard

    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: False)
    assert collector._on_press(keyboard.KeyCode.from_char("a")) is None
    assert collector._on_press(keyboard.Key.space) is None
    assert not collector.paused.is_set()
    assert not collector.active_action_keys
    assert not collector.manifest_path.exists()


def test_startup_prompt_uses_configured_keys_and_automatic_idle(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"j": "left", "l": "right"}, "MuMu")
    prompt = collector.startup_prompt()
    assert "J=left, L=right" in prompt
    assert "automatically records nothing" in prompt
    assert "N=" not in prompt and "Backspace" not in prompt
    assert "Esc exits globally" in prompt


def test_manual_nothing_key_is_ignored_as_deprecated_mapping(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left", "n": "nothing"}, "MuMu")
    assert collector.action_keys == {"a": "left"}
    assert collector.ignored_nothing_keys == ["n"]


def test_run_reports_runtime_source_and_joins_listener(monkeypatch, tmp_path: Path, capsys) -> None:
    from pynput import keyboard
    import sys

    state = {"joined": False}

    class FakeListener:
        def __init__(self, on_press, on_release):
            self.on_press = on_press
            self.on_release = on_release
        def start(self):
            pass
        def wait(self):
            collector.stop_event.set()
        def is_alive(self):
            return False
        def stop(self):
            pass
        def join(self, timeout=None):
            state["joined"] = True

    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"j": "left", "l": "right"}, "MuMu", focus_check=lambda _: False)
    monkeypatch.setattr(keyboard, "Listener", FakeListener)
    session = collector.run()
    output = capsys.readouterr().out
    assert session.is_dir()
    assert state["joined"]
    assert f"Runtime Python: {sys.executable}" in output
    expected_source = Path(__file__).resolve().parents[1] / "src" / "parkour_ai" / "collector.py"
    assert f"Collector source: {expected_source}" in output
    assert "J=left, L=right" in output
    assert "N=" not in output and "Backspace" not in output


def test_stale_action_frame_triggers_synchronous_pre_action_capture(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True, max_frame_age_ms=10)
    collector.session_dir.mkdir(parents=True)
    stale = BufferedFrame(time.monotonic_ns() - 100_000_000, Image.new("RGB", (8, 8), (90, 90, 90)), 1)
    with collector.frames_lock:
        collector.frames.append(stale)
    previous_action_ns = stale.captured_ns - 1
    collector.last_game_action_ns = previous_action_ns
    event_ns = time.monotonic_ns()

    assert collector._record_action("a", "left", event_ns, previous_action_ns)
    row = json.loads(collector.manifest_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["action"] == "left"
    assert row["frame_captured_ns"] == event_ns
    assert row["frame_fresh"] is True
    assert row["capture_mode"] == "synchronous_pre_action"
    with Image.open(collector.session_dir / row["image"]) as image:
        assert image.getpixel((0, 0)) == (1, 2, 3)


def test_back_to_back_actions_never_reuse_pre_first_action_frame(tmp_path: Path) -> None:
    from pynput import keyboard

    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left", "d": "right"}, "MuMu", focus_check=lambda _: True)
    collector.session_dir.mkdir(parents=True)
    time.sleep(0.01)
    captured_ns = time.monotonic_ns()
    with collector.frames_lock:
        collector.frames.append(BufferedFrame(captured_ns, Image.new("RGB", (8, 8), (10, 20, 30)), 7))

    assert collector._on_press(keyboard.KeyCode.from_char("a")) is None
    first_event_ns = collector.last_game_action_ns
    collector._on_release(keyboard.KeyCode.from_char("a"))
    assert collector._on_press(keyboard.KeyCode.from_char("d")) is None

    rows = [json.loads(line) for line in collector.manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [row["action"] for row in rows] == ["left", "right"]
    assert rows[0]["frame_id"] == 7
    assert rows[0]["capture_mode"] == "buffered"
    assert rows[1]["capture_mode"] == "synchronous_pre_action"
    assert rows[1]["frame_captured_ns"] >= first_event_ns
    assert rows[1]["frame_id"] != rows[0]["frame_id"]


def test_action_without_buffer_still_gets_synchronous_screen(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"d": "right"}, "MuMu", focus_check=lambda _: True)
    collector.session_dir.mkdir(parents=True)
    assert collector._record_action("d", "right")
    row = json.loads(collector.manifest_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["action"] == "right"
    assert row["capture_mode"] == "synchronous_pre_action"


def test_missing_buffer_and_failed_capture_stops_instead_of_silent_drop(tmp_path: Path) -> None:
    from pynput import keyboard

    def broken_screenshot() -> Image.Image:
        raise OSError("capture unavailable")

    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True, screenshot_source=broken_screenshot)
    collector.session_dir.mkdir(parents=True)
    assert collector._on_press(keyboard.KeyCode.from_char("a")) is False
    assert collector.stop_event.is_set()
    assert "Failed to capture the pre-action screen" in str(collector.error)
    assert not collector.manifest_path.exists()


def test_stale_buffer_is_retained_if_synchronous_fallback_fails(tmp_path: Path) -> None:
    def broken_screenshot() -> Image.Image:
        raise OSError("capture unavailable")

    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True, max_frame_age_ms=10, screenshot_source=broken_screenshot)
    collector.session_dir.mkdir(parents=True)
    stale = BufferedFrame(time.monotonic_ns() - 100_000_000, Image.new("RGB", (8, 8), (9, 8, 7)), 1)
    with collector.frames_lock:
        collector.frames.append(stale)
    previous_action_ns = stale.captured_ns - 1
    collector.last_game_action_ns = previous_action_ns

    assert collector._record_action("a", "left", previous_action_ns=previous_action_ns)
    row = json.loads(collector.manifest_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["frame_fresh"] is False
    assert row["capture_mode"] == "stale_buffer_fallback"


def test_action_drops_stale_idle_frame_only(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True, max_frame_age_ms=10)
    collector.session_dir.mkdir(parents=True)
    stale = BufferedFrame(time.monotonic_ns() - 100_000_000, Image.new("RGB", (8, 8)), 1)
    assert collector._maybe_record_nothing(stale) is False
    assert not collector.manifest_path.exists()


def test_idle_sample_is_generated_without_pressing_n(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left", "d": "right", "w": "jump", "s": "slide"}, "MuMu", nothing_sample_interval_ms=350, idle_grace_ms=180, focus_check=lambda _: True)
    collector.session_dir.mkdir(parents=True)
    collector.session_started_ns = time.monotonic_ns()
    first = BufferedFrame(collector.last_action_transition_ns + 200_000_000, Image.new("RGB", (8, 8)), 1)
    assert collector._maybe_record_nothing(first) is True
    row = json.loads(collector.manifest_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["action"] == "nothing"
    assert row["key"] == "auto"
    assert row["label_source"] == "idle"
    too_soon = BufferedFrame(first.captured_ns + 100_000_000, first.image, 2)
    assert collector._maybe_record_nothing(too_soon) is False


def test_idle_sample_is_suppressed_while_action_is_held_or_in_grace(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", nothing_sample_interval_ms=350, idle_grace_ms=180, focus_check=lambda _: True)
    collector.session_dir.mkdir(parents=True)
    now = time.monotonic_ns()
    frame = BufferedFrame(now + 500_000_000, Image.new("RGB", (8, 8)), 1)
    collector.active_action_keys.add("a")
    assert collector._maybe_record_nothing(frame) is False
    collector.active_action_keys.clear()
    collector.last_action_transition_ns = frame.captured_ns - 100_000_000
    assert collector._maybe_record_nothing(frame) is False


def test_action_promotes_idle_label_when_both_use_same_pre_action_frame(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", nothing_sample_interval_ms=350, idle_grace_ms=0, focus_check=lambda _: True)
    collector.session_dir.mkdir(parents=True)
    frame = BufferedFrame(collector.last_action_transition_ns + 1, Image.new("RGB", (8, 8), (4, 5, 6)), 12)
    with collector.frames_lock:
        collector.frames.append(frame)
    assert collector._maybe_record_nothing(frame)
    event_ns = frame.captured_ns + 50_000_000

    assert collector._record_action("a", "left", event_ns, previous_action_ns=0)
    rows = [json.loads(line) for line in collector.manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["action"] == "left"
    assert rows[0]["label_source"] == "keyboard"
    assert rows[0]["promoted_from_idle"] is True
    assert rows[0]["frame_id"] == 12
    assert len(list(collector.frames_dir.glob("*.png"))) == 1


def test_collision_mark_is_reversible_and_keeps_training_images(tmp_path: Path) -> None:
    from parkour_ai.review import active_exclusions, cancel_exclusion

    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True)
    collector.session_dir.mkdir(parents=True)
    now = time.monotonic_ns()
    collector.session_started_ns = now - 10_000_000_000
    with collector.frames_lock:
        collector.frames.append(BufferedFrame(now - 1_000_000, Image.new("RGB", (8, 8)), 1))
    collector._record_action("a", "left", event_ns=now)
    manifest_before = collector.manifest_path.read_bytes()
    images_before = list(collector.frames_dir.glob("*.png"))

    marker = collector.mark_collision(now)
    assert marker is not None
    assert marker["start_ns"] == now - 6_000_000_000
    assert marker["end_ns"] == now + 3_000_000_000
    assert len(active_exclusions(collector.session_dir)) == 1
    assert cancel_exclusion(collector.session_dir, marker["event_id"]) is True
    assert active_exclusions(collector.session_dir) == []
    assert collector.manifest_path.read_bytes() == manifest_before
    assert list(collector.frames_dir.glob("*.png")) == images_before


def test_review_timeline_is_downscaled_jpeg(tmp_path: Path) -> None:
    collector = DemonstrationCollector(FakeDevice(), tmp_path, {"a": "left"}, "MuMu", review_max_dimension=160, focus_check=lambda _: True)
    collector.session_dir.mkdir(parents=True)
    collector._persist_review_frame(Image.new("RGB", (400, 320), (5, 6, 7)), time.monotonic_ns())
    rows = [json.loads(line) for line in collector.timeline_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["type"] == "frame"
    assert rows[0]["frame_id"] == 0
    assert rows[0]["capture_source"] == "adb"
    with Image.open(collector.session_dir / rows[0]["image"]) as image:
        assert image.format == "JPEG"
        assert max(image.size) <= 160


def test_remove_latest_sample_deletes_manifest_line_and_image(tmp_path: Path) -> None:
    collector = DemonstrationCollector(
        FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True
    )
    collector.session_dir.mkdir(parents=True)
    captured = time.monotonic_ns()
    frame = BufferedFrame(captured, Image.new("RGB", (20, 10), (7, 8, 9)), 1)
    assert collector._write_sample(frame, "left", "a", "keyboard", captured)
    row = json.loads(collector.manifest_path.read_text(encoding="utf-8").splitlines()[0])
    image_path = collector.session_dir / row["image"]
    assert image_path.is_file()

    removed = collector.remove_latest_sample()
    assert removed is not None
    assert removed["action"] == "left"
    assert collector.manifest_path.read_text(encoding="utf-8") == ""
    assert not image_path.exists()
    assert collector.remove_latest_sample() is None


def test_remove_latest_sample_handles_promoted_idle(tmp_path: Path) -> None:
    collector = DemonstrationCollector(
        FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True
    )
    collector.session_dir.mkdir(parents=True)
    captured = time.monotonic_ns()
    frame = BufferedFrame(captured, Image.new("RGB", (20, 10), (1, 2, 3)), 7)
    assert collector._write_sample(frame, "nothing", "auto", "idle", captured)
    assert collector._promote_idle_sample(frame, "a", "left", captured + 1_000_000)

    removed = collector.remove_latest_sample()
    assert removed is not None
    assert removed["action"] == "left"
    assert collector.manifest_path.read_text(encoding="utf-8") == ""
    assert not (collector.session_dir / removed["image"]).exists()


def test_undo_request_file_triggers_removal(tmp_path: Path) -> None:
    collector = DemonstrationCollector(
        FakeDevice(), tmp_path, {"a": "left"}, "MuMu", focus_check=lambda _: True
    )
    collector.session_dir.mkdir(parents=True)
    captured = time.monotonic_ns()
    frame = BufferedFrame(captured, Image.new("RGB", (20, 10), (4, 5, 6)), 3)
    assert collector._write_sample(frame, "left", "a", "keyboard", captured)
    (tmp_path / ".collector_undo_request").write_text("1", encoding="utf-8")

    collector._consume_undo_request()
    assert not (tmp_path / ".collector_undo_request").exists()
    assert collector.manifest_path.read_text(encoding="utf-8") == ""
