from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from parkour_ai.dataset import Sample, load_samples, split_by_session


def _write_sample(
    root: Path,
    session_id: str,
    name: str,
    action: str = "nothing",
    timestamp_ns: int = 1,
    include_capture_time: bool = True,
    frame_age_ms: float | None = None,
    frame_offset_ms: float | None = None,
) -> Sample:
    session_dir = root / "sessions" / session_id
    frames = session_dir / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    filename = f"{name}.png"
    Image.new("RGB", (12, 12), (20, 40, 60)).save(frames / filename)
    record = {
        "image": f"frames/{filename}",
        "action": action,
        "key": "n",
        "session_id": session_id,
        "monotonic_ns": timestamp_ns,
    }
    if include_capture_time:
        record["frame_captured_ns"] = timestamp_ns
    if frame_age_ms is not None:
        record["frame_age_ms"] = frame_age_ms
    if frame_offset_ms is not None:
        record["frame_offset_ms"] = frame_offset_ms
    with (session_dir / "manifest.jsonl").open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps(record) + "\n")
    return Sample(frames / filename, action, "n", session_id, timestamp_ns)



def test_split_by_session_never_leaks_sessions() -> None:
    # Build independent sessions under the pytest temporary directory.
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        samples = [_write_sample(root, f"session-{index}", "frame") for index in range(5)]
        train, validation = split_by_session(samples, validation_fraction=0.2, seed=12)
        train_sessions = {sample.session_id for sample in train}
        validation_sessions = {sample.session_id for sample in validation}
        assert train and validation
        assert train_sessions.isdisjoint(validation_sessions)
        assert len(train) + len(validation) == len(samples)


def test_split_requires_multiple_sessions() -> None:
    one = Sample(Path("frame.png"), "left", "a", "session-1", 1)
    with pytest.raises(ValueError, match="At least two collection sessions"):
        split_by_session([one], validation_fraction=0.2, seed=1)


def test_load_samples_skips_path_escape(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "session-1"
    session_dir.mkdir(parents=True)
    outside = tmp_path / "outside.png"
    Image.new("RGB", (4, 4)).save(outside)
    record = {
        "image": "../../outside.png",
        "action": "left",
        "key": "a",
        "session_id": "session-1",
        "monotonic_ns": 1,
    }
    (session_dir / "manifest.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No valid image samples"):
        load_samples(tmp_path)


def test_load_samples_reads_valid_manifest(tmp_path: Path) -> None:
    _write_sample(tmp_path, "session-1", "frame", "jump")
    samples, warnings = load_samples(tmp_path)
    assert len(samples) == 1
    assert samples[0].action == "jump"
    assert samples[0].session_id == "session-1"
    assert warnings == []


def test_timing_filter_drops_old_and_post_key_action_frames(tmp_path: Path) -> None:
    _write_sample(tmp_path, "session-1", "good", "left", frame_age_ms=12, frame_offset_ms=12)
    _write_sample(tmp_path, "session-1", "old", "right", frame_age_ms=120, frame_offset_ms=120)
    _write_sample(tmp_path, "session-1", "post", "jump", frame_age_ms=0, frame_offset_ms=-5)
    _write_sample(tmp_path, "session-1", "idle", "nothing")
    samples, warnings = load_samples(tmp_path, max_action_frame_age_ms=80)
    assert {sample.action for sample in samples} == {"left", "nothing"}
    assert any("timing filter" in warning for warning in warnings)


# --- review ---

import json
from pathlib import Path

from PIL import Image

from parkour_ai.dataset import load_samples
from parkour_ai.review import (
    _fit_window,
    active_exclusions,
    add_exclusion,
    cancel_exclusion,
    contains_timestamp,
    count_active_rejected_samples,
    count_excluded_samples,
    load_review_frames,
    reject_sample,
    rejected_sample_images,
    restore_sample,
    list_sessions,
    SampleReviewQueue,
)


def _write_review_sample(
    root: Path,
    session: str,
    name: str,
    event_ns: int,
    frame_ns: int,
    action: str = "nothing",
    source: str = "idle",
    key: str = "auto",
) -> Path:
    directory = root / "sessions" / session
    (directory / "frames").mkdir(parents=True, exist_ok=True)
    image_path = directory / "frames" / f"{name}.png"
    Image.new("RGB", (8, 8), (5, 6, 7)).save(image_path)
    row = {
        "image": f"frames/{name}.png",
        "action": action,
        "key": key,
        "label_source": source,
        "session_id": session,
        "monotonic_ns": event_ns,
        "frame_captured_ns": frame_ns,
        "frame_id": frame_ns,
        "crop_contract": {},
    }
    with (directory / "manifest.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    return image_path


def test_half_open_ranges_exclude_using_captured_frame_timestamp(tmp_path: Path) -> None:
    session = tmp_path / "sessions" / "s1"
    excluded_image = _write_review_sample(tmp_path, "s1", "before_collision", 105, 100)
    kept_image = _write_review_sample(tmp_path, "s1", "after_window", 205, 200)
    marker = add_exclusion(session, 100, 150, source="review", reason="collision")

    samples, warnings = load_samples(tmp_path)
    assert [sample.image_path for sample in samples] == [kept_image]
    assert any("1 sample(s) excluded" in warning for warning in warnings)
    assert count_excluded_samples(session, 100, 150) == 1
    assert contains_timestamp(100, active_exclusions(session))
    assert not contains_timestamp(150, active_exclusions(session))
    assert excluded_image.exists()
    assert len((session / "manifest.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    assert cancel_exclusion(session, marker["event_id"])
    restored, _ = load_samples(tmp_path)
    assert len(restored) == 2


def test_legacy_sample_falls_back_to_action_timestamp(tmp_path: Path) -> None:
    session = tmp_path / "sessions" / "legacy"
    _write_review_sample(tmp_path, "legacy", "legacy", 125, 125)
    manifest = session / "manifest.jsonl"
    row = json.loads(manifest.read_text(encoding="utf-8"))
    row.pop("frame_captured_ns")
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    add_exclusion(session, 100, 150, source="review")

    try:
        load_samples(tmp_path)
    except ValueError as exc:
        assert "No valid image samples" in str(exc)
    else:
        raise AssertionError("legacy sample in excluded action-time interval should be filtered")


def test_cancel_restores_active_interval_without_removing_log(tmp_path: Path) -> None:
    session = tmp_path / "sessions" / "s1"
    event = add_exclusion(session, 10, 20, source="review")
    assert cancel_exclusion(session, event["event_id"])
    assert active_exclusions(session) == []
    assert len((session / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_rejecting_one_wrong_operation_keeps_other_samples_and_source_files(tmp_path: Path) -> None:
    _write_review_sample(tmp_path, "s1", "wrong_left", 100, 100)
    _write_review_sample(tmp_path, "s1", "right_ok", 200, 200)
    session = tmp_path / "sessions" / "s1"
    manifest_before = (session / "manifest.jsonl").read_bytes()

    event = reject_sample(session, "frames/wrong_left.png")
    assert rejected_sample_images(session) == {"frames/wrong_left.png"}
    assert count_active_rejected_samples(session) == 1

    samples, warnings = load_samples(tmp_path)
    assert [sample.image_path.name for sample in samples] == ["right_ok.png"]
    assert any("excluded" in warning for warning in warnings)
    assert (session / "manifest.jsonl").read_bytes() == manifest_before
    assert (session / "frames" / "wrong_left.png").exists()

    assert restore_sample(session, "frames/wrong_left.png")
    assert rejected_sample_images(session) == set()
    restored, _ = load_samples(tmp_path)
    assert len(restored) == 2
    assert event["type"] == "exclude_sample"


def test_reject_sample_rejects_unsafe_paths(tmp_path: Path) -> None:
    import pytest

    session = tmp_path / "sessions" / "s1"
    session.mkdir(parents=True)
    with pytest.raises(ValueError, match="invalid sample image path"):
        reject_sample(session, "../../outside.png")


def test_review_queue_is_time_ordered_and_hides_idle_by_default(tmp_path: Path) -> None:
    _write_review_sample(tmp_path, "s1", "later_left", 300, 300, action="left", source="keyboard", key="a")
    _write_review_sample(tmp_path, "s1", "early_jump", 100, 100, action="jump", source="keyboard", key="w")
    _write_review_sample(tmp_path, "s1", "idle_mid", 200, 200)
    session = tmp_path / "sessions" / "s1"

    queue = SampleReviewQueue(session)
    assert [Path(str(row["image"])).name for row in queue.rows] == ["early_jump.png", "later_left.png"]
    assert queue.total == 2
    assert queue.summary()["rejected"] == 0
    assert queue.current()["action"] == "jump"
    queue.next()
    assert queue.current()["action"] == "left"

    with_idle = SampleReviewQueue(session, include_idle=True)
    assert with_idle.total == 3


def test_review_queue_reject_keep_undo_and_rejected_filter(tmp_path: Path) -> None:
    _write_review_sample(tmp_path, "s1", "first", 100, 100, action="left", source="keyboard", key="a")
    _write_review_sample(tmp_path, "s1", "second", 200, 200, action="right", source="keyboard", key="d")
    session = tmp_path / "sessions" / "s1"
    queue = SampleReviewQueue(session)

    assert queue.reject_current()
    assert queue.current_rejected()
    assert rejected_sample_images(session) == {"frames/first.png"}
    assert queue.summary()["rejected"] == 1

    queue.next()
    assert queue.current_rejected() is False
    assert queue.reject_current()
    assert len(rejected_sample_images(session)) == 2

    assert queue.undo_last()
    assert len(rejected_sample_images(session)) == 1
    assert Path(str(queue.current()["image"])).name == "second.png"

    queue.index = 0
    assert queue.keep_current()
    assert rejected_sample_images(session) == set()
    assert queue.undo_last()
    assert rejected_sample_images(session) == {"frames/first.png"}

    only_rejected = SampleReviewQueue(session, only_rejected=True)
    assert only_rejected.total == 1
    assert Path(str(only_rejected.current()["image"])).name == "first.png"


def test_session_listing_reports_counts_and_rejections(tmp_path: Path) -> None:
    _write_review_sample(tmp_path, "s1", "first", 100, 100, action="jump", source="keyboard", key="w")
    _write_review_sample(tmp_path, "s1", "idle", 200, 200)
    session = tmp_path / "sessions" / "s1"
    reject_sample(session, "frames/first.png")

    infos = list_sessions(tmp_path)
    assert len(infos) == 1
    info = infos[0]
    assert info.name == "s1"
    assert info.total == 2
    assert info.actions == {"jump": 1, "nothing": 1}
    assert info.rejected == 1
    assert info.capture_sources == {"unknown": 2}


def test_review_queue_only_idle_filter(tmp_path: Path) -> None:
    _write_review_sample(tmp_path, "s1", "jump", 100, 100, action="jump", source="keyboard", key="w")
    _write_review_sample(tmp_path, "s1", "idle_a", 200, 200)
    _write_review_sample(tmp_path, "s1", "idle_b", 300, 300)
    session = tmp_path / "sessions" / "s1"
    queue = SampleReviewQueue(session, only_idle=True)
    assert [Path(str(row["image"])).name for row in queue.rows] == ["idle_a.png", "idle_b.png"]


def test_window_fit_leaves_room_above_taskbar() -> None:
    class FakeRoot:
        def __init__(self):
            self.geometry_value = ""
        def winfo_screenwidth(self):
            return 1536
        def winfo_screenheight(self):
            return 864
        def geometry(self, value):
            self.geometry_value = value

    root = FakeRoot()
    _fit_window(root, 760, 900)
    size = root.geometry_value.split("+")[0]
    width, height = map(int, size.split("x"))
    assert width == 760
    assert height <= 864 - 110
    assert height < 900


def test_timeline_reader_ignores_paths_outside_session(tmp_path: Path) -> None:
    session = tmp_path / "sessions" / "s1"
    timeline_dir = session / "review_frames"
    timeline_dir.mkdir(parents=True)
    image = timeline_dir / "00000000.jpg"
    Image.new("RGB", (16, 10)).save(image)
    outside = tmp_path / "outside.jpg"
    Image.new("RGB", (16, 10)).save(outside)
    (session / "timeline.jsonl").write_text(
        json.dumps({"type": "frame", "frame_id": 0, "image": "review_frames/00000000.jpg", "frame_captured_ns": 100}) + "\n"
        + json.dumps({"type": "frame", "frame_id": 1, "image": "../../outside.jpg", "frame_captured_ns": 200}) + "\n",
        encoding="utf-8",
    )
    frames = load_review_frames(session)
    assert len(frames) == 1
    assert frames[0].frame_id == 0
