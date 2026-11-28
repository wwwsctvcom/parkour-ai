"""Session frame playback and reversible sample-range exclusions."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ACTION_LABELS = {
    "left": "LEFT ←",
    "right": "RIGHT →",
    "jump": "JUMP ↑",
    "slide": "SLIDE ↓",
    "nothing": "IDLE",
}
ACTION_COLORS = {
    "left": "#1565c0",
    "right": "#6a1b9a",
    "jump": "#2e7d32",
    "slide": "#ef6c00",
    "nothing": "#546e7a",
}


def _fit_window(root, width: int, height: int) -> None:
    """Keep dialogs above the Windows taskbar even at high display scaling."""
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    width = min(width, max(480, screen_width - 40))
    height = min(height, max(420, screen_height - 110))
    x = max(0, (screen_width - width) // 2)
    y = max(0, (screen_height - height) // 2 - 20)
    root.geometry(f"{width}x{height}+{x}+{y}")


@dataclass(frozen=True)
class ReviewFrame:
    frame_id: int
    image_path: Path
    monotonic_ns: int
    held_actions: tuple[str, ...]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    rows = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL record at {source}:{line_number}: {exc}") from exc
        if isinstance(item, dict):
            rows.append(item)
    return rows


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()


def active_exclusions(session_dir: str | Path) -> list[dict[str, Any]]:
    """Return active half-open exclusions, honoring appended cancellation events."""
    events = read_jsonl(Path(session_dir) / "events.jsonl")
    cancelled = {
        str(row.get("event_id"))
        for row in events
        if row.get("type") == "cancel_interval" and row.get("event_id")
    }
    return [
        row
        for row in events
        if row.get("type") == "exclude_interval"
        and row.get("event_id")
        and str(row["event_id"]) not in cancelled
        and int(row.get("start_ns", 0)) < int(row.get("end_ns", 0))
    ]


def contains_timestamp(timestamp_ns: int, intervals: Iterable[dict[str, Any]]) -> bool:
    return any(int(row["start_ns"]) <= timestamp_ns < int(row["end_ns"]) for row in intervals)


def exclusion_for_range(
    start_ns: int,
    end_ns: int,
    *,
    source: str = "review",
    reason: str = "collision",
    marker_ns: int | None = None,
    created_ns: int | None = None,
) -> dict[str, Any]:
    if start_ns < 0 or end_ns <= start_ns:
        raise ValueError("exclusion range must satisfy 0 <= start_ns < end_ns")
    return {
        "schema_version": 1,
        "type": "exclude_interval",
        "event_id": uuid.uuid4().hex,
        "source": source,
        "reason": reason,
        "start_ns": int(start_ns),
        "end_ns": int(end_ns),
        "marker_ns": int(marker_ns) if marker_ns is not None else None,
        "created_ns": int(created_ns if created_ns is not None else time.monotonic_ns()),
    }


def add_exclusion(session_dir: str | Path, start_ns: int, end_ns: int, **metadata: Any) -> dict[str, Any]:
    record = exclusion_for_range(start_ns, end_ns, **metadata)
    append_jsonl(Path(session_dir) / "events.jsonl", record)
    return record


def cancel_exclusion(session_dir: str | Path, event_id: str) -> bool:
    active_ids = {str(row["event_id"]) for row in active_exclusions(session_dir)}
    if event_id not in active_ids:
        return False
    append_jsonl(
        Path(session_dir) / "events.jsonl",
        {
            "schema_version": 1,
            "type": "cancel_interval",
            "event_id": event_id,
            "created_ns": time.monotonic_ns(),
        },
    )
    return True


def count_active_excluded_samples(session_dir: str | Path) -> int:
    intervals = active_exclusions(session_dir)
    manifest = read_jsonl(Path(session_dir) / "manifest.jsonl")
    count = 0
    for row in manifest:
        try:
            timestamp = int(row.get("frame_captured_ns", row["monotonic_ns"]))
        except (KeyError, TypeError, ValueError):
            continue
        if contains_timestamp(timestamp, intervals):
            count += 1
    return count


def load_review_frames(session_dir: str | Path) -> list[ReviewFrame]:
    session = Path(session_dir)
    timeline = read_jsonl(session / "timeline.jsonl")
    frames = []
    for row in timeline:
        if row.get("type") != "frame":
            continue
        image_path = (session / str(row.get("image", ""))).resolve()
        if not image_path.is_relative_to(session.resolve()) or not image_path.is_file():
            continue
        try:
            timestamp = int(row["frame_captured_ns"])
            frame_id = int(row["frame_id"])
            held = tuple(str(value) for value in row.get("held_actions", []))
        except (KeyError, TypeError, ValueError):
            continue
        frames.append(ReviewFrame(frame_id, image_path, timestamp, held))
    frames.sort(key=lambda item: (item.monotonic_ns, item.frame_id))
    return frames


def count_excluded_records(records: Iterable[dict[str, Any]], intervals: Iterable[dict[str, Any]]) -> int:
    count = 0
    interval_list = list(intervals)
    for row in records:
        try:
            timestamp = int(row.get("frame_captured_ns", row["monotonic_ns"]))
        except (KeyError, TypeError, ValueError):
            continue
        if contains_timestamp(timestamp, interval_list):
            count += 1
    return count


def _normalized_image_path(relative_path: str) -> str:
    value = str(relative_path).replace("\\", "/").strip()
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"invalid sample image path: {relative_path!r}")
    return value


def rejected_sample_images(session_dir: str | Path) -> set[str]:
    """Return image paths of individually rejected labeled samples."""
    events = read_jsonl(Path(session_dir) / "events.jsonl")
    rejected: dict[str, str] = {}
    for row in events:
        if row.get("type") == "exclude_sample" and row.get("image"):
            rejected[str(row["image"])] = str(row.get("event_id", ""))
        elif row.get("type") == "restore_sample":
            image = str(row.get("image", ""))
            event_id = str(row.get("restored_event_id", ""))
            if event_id and rejected.get(image) == event_id:
                rejected.pop(image, None)
            elif not event_id:
                rejected.pop(image, None)
    return set(rejected)


def reject_sample(session_dir: str | Path, image: str, reason: str = "wrong_operation") -> dict[str, Any]:
    """Mark one labeled sample as wrong; it is ignored by training but preserved on disk."""
    normalized = _normalized_image_path(image)
    session = Path(session_dir)
    if not (session / normalized).is_file():
        raise FileNotFoundError(f"sample image not found: {session / normalized}")
    record = {
        "schema_version": 1,
        "type": "exclude_sample",
        "event_id": uuid.uuid4().hex,
        "source": "review",
        "reason": reason,
        "image": normalized,
        "created_ns": time.monotonic_ns(),
    }
    append_jsonl(session / "events.jsonl", record)
    return record


def restore_sample(session_dir: str | Path, image: str) -> bool:
    """Undo a sample rejection by appending a restore event."""
    normalized = _normalized_image_path(image)
    session = Path(session_dir)
    events = read_jsonl(session / "events.jsonl")
    active_event_id = None
    for row in events:
        if row.get("type") == "exclude_sample" and str(row.get("image")) == normalized:
            active_event_id = str(row.get("event_id", ""))
    if not active_event_id or normalized not in rejected_sample_images(session):
        return False
    append_jsonl(
        session / "events.jsonl",
        {
            "schema_version": 1,
            "type": "restore_sample",
            "image": normalized,
            "restored_event_id": active_event_id,
            "created_ns": time.monotonic_ns(),
        },
    )
    return True


def count_active_rejected_samples(session_dir: str | Path) -> int:
    return len(rejected_sample_images(session_dir))


def count_active_excluded_samples(session_dir: str | Path) -> int:
    return count_excluded_records(
        read_jsonl(Path(session_dir) / "manifest.jsonl"),
        active_exclusions(session_dir),
    )


def count_excluded_samples(session_dir: str | Path, start_ns: int, end_ns: int) -> int:
    if start_ns < 0 or end_ns <= start_ns:
        raise ValueError("exclusion range must satisfy 0 <= start_ns < end_ns")
    manifest = read_jsonl(Path(session_dir) / "manifest.jsonl")
    interval = {"start_ns": start_ns, "end_ns": end_ns}
    return count_excluded_records(manifest, [interval])


class TimelineReviewer:
    """Advanced timeline/range review UI; sample-level helpers remain headless-testable."""

    def __init__(
        self,
        session_dir: str | Path,
        pre_seconds: float = 6.0,
        post_seconds: float = 3.0,
        root=None,
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk
        from PIL import Image, ImageTk

        self.tk = tk
        self.messagebox = messagebox
        self.session_dir = Path(session_dir)
        self.frames = load_review_frames(self.session_dir)
        if not self.frames:
            raise ValueError(f"No review timeline frames found in {self.session_dir}; run collect first.")
        self.manifest_records = read_jsonl(self.session_dir / "manifest.jsonl")
        self.pre_seconds = max(0.0, pre_seconds)
        self.post_seconds = max(0.0, post_seconds)
        self.index = 0
        self.playing = False
        self._updating_slider = False
        self.mark_start_ns: int | None = None
        self.mark_end_ns: int | None = None
        self._refresh_annotations()
        self.root = root if root is not None else tk.Tk()
        self.root.title(f"Parkour timeline review — {self.session_dir.name}")
        _fit_window(self.root, 900, 720)
        self.root.minsize(640, 480)
        self.image_label = ttk.Label(self.root)
        self.image_label.pack(padx=10, pady=10)
        self.photo = None
        self.status = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status).pack(fill="x", padx=10)
        self.position = tk.IntVar(value=0)
        self.slider = tk.Scale(
            self.root,
            variable=self.position,
            from_=0,
            to=max(0, len(self.frames) - 1),
            orient="horizontal",
            showvalue=False,
            command=self._slider_changed,
        )
        self.slider.pack(fill="x", padx=10)
        bar = ttk.Frame(self.root)
        bar.pack(pady=8)
        self._button(bar, "⏮ Prev collision", self._prev_marker)
        self._button(bar, "◀ Frame", lambda: self._step(-1))
        self._button(bar, "Play / Pause", self._toggle_play)
        self._button(bar, "Frame ▶", lambda: self._step(1))
        self._button(bar, "Next collision ⏭", self._next_marker)
        bar2 = ttk.Frame(self.root)
        bar2.pack(pady=4)
        self._button(bar2, "Collision ± pre/post", self._set_collision_window)
        self._button(bar2, "Set range start", self._set_start)
        self._button(bar2, "Set range end", self._set_end)
        self._button(bar2, "Exclude range", self._exclude_range)
        self._button(bar2, "Undo latest exclusion", self._cancel_latest)

        panel = ttk.LabelFrame(self.root, text="Labeled operations — double-click to seek, Delete rejects selection")
        panel.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.sample_list = tk.Listbox(panel, height=8, exportselection=False)
        scrollbar = ttk.Scrollbar(panel, orient="vertical", command=self.sample_list.yview)
        self.sample_list.configure(yscrollcommand=scrollbar.set)
        self.sample_list.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.sample_list.bind("<<ListboxSelect>>", self._sample_selected)
        self.sample_list.bind("<Double-Button-1>", self._sample_selected)
        bar3 = ttk.Frame(self.root)
        bar3.pack(pady=(0, 8))
        self._button(bar3, "Reject selected sample", self._reject_selected)
        self._button(bar3, "Restore selected sample", self._restore_selected)
        self._button(bar3, "Restore last rejected", self._restore_last_rejected)
        self.sample_rows = [
            row for row in self.manifest_records
            if str(row.get("label_source", "keyboard")) != "idle" and row.get("image")
        ]
        self._refresh_sample_list()

        self.root.bind("<Left>", lambda _event: self._step(-1))
        self.root.bind("<Right>", lambda _event: self._step(1))
        self.root.bind("<space>", lambda _event: self._toggle_play())
        self.root.bind("<Delete>", lambda _event: self._reject_selected())
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self._render()

    def _refresh_annotations(self) -> None:
        self.events = active_exclusions(self.session_dir)
        self.excluded_count = count_excluded_records(self.manifest_records, self.events)
        self.rejected_images = rejected_sample_images(self.session_dir)

    def _refresh_sample_list(self) -> None:
        if not hasattr(self, "sample_list"):
            return
        first_ns = self.frames[0].monotonic_ns
        self.sample_list.delete(0, self.tk.END)
        for row in self.sample_rows:
            try:
                timestamp_ns = int(row.get("frame_captured_ns", row["monotonic_ns"]))
            except (KeyError, TypeError, ValueError):
                timestamp_ns = first_ns
            prefix = "[rejected] " if str(row.get("image")) in self.rejected_images else ""
            self.sample_list.insert(
                self.tk.END,
                f"{prefix}{(timestamp_ns - first_ns) / 1e9:7.2f}s  {row.get('action', '?'):<6} "
                f"key={row.get('key', '')}  {Path(str(row.get('image', ''))).name}",
            )

    def _selected_sample(self) -> dict[str, Any] | None:
        selection = self.sample_list.curselection()
        if not selection:
            return None
        index = int(selection[0])
        return self.sample_rows[index] if 0 <= index < len(self.sample_rows) else None

    def _sample_selected(self, _event=None) -> None:
        row = self._selected_sample()
        if row is None:
            return
        try:
            timestamp_ns = int(row.get("frame_captured_ns", row["monotonic_ns"]))
        except (KeyError, TypeError, ValueError):
            return
        self._jump_ns(timestamp_ns)

    def _reject_selected(self) -> None:
        row = self._selected_sample()
        if row is None:
            self.messagebox.showinfo("Select sample", "Select a labeled operation in the list first.")
            return
        image = str(row["image"])
        if image in self.rejected_images:
            return
        reject_sample(self.session_dir, image)
        self._refresh_annotations()
        self._refresh_sample_list()
        self._render()

    def _restore_selected(self) -> None:
        row = self._selected_sample()
        if row is None:
            return
        if restore_sample(self.session_dir, str(row["image"])):
            self._refresh_annotations()
            self._refresh_sample_list()
            self._render()

    def _restore_last_rejected(self) -> None:
        rejected = self.rejected_images
        if not rejected:
            return
        restore_sample(self.session_dir, sorted(rejected)[-1])
        self._refresh_annotations()
        self._refresh_sample_list()
        self._render()

    def _button(self, parent, label: str, callback) -> None:
        from tkinter import ttk

        ttk.Button(parent, text=label, command=callback).pack(side="left", padx=3)

    def _slider_changed(self, value: str) -> None:
        if self._updating_slider:
            return
        self.index = max(0, min(len(self.frames) - 1, int(float(value))))
        self._render()

    def _render(self) -> None:
        from PIL import Image, ImageTk

        frame = self.frames[self.index]
        with Image.open(frame.image_path) as source:
            image = source.convert("RGB")
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo)
        first_ns = self.frames[0].monotonic_ns
        seconds = (frame.monotonic_ns - first_ns) / 1_000_000_000
        start_display = f"{(self.mark_start_ns - first_ns) / 1_000_000_000:.2f}s" if self.mark_start_ns is not None else "unset"
        end_display = f"{(self.mark_end_ns - first_ns) / 1_000_000_000:.2f}s" if self.mark_end_ns is not None else "unset"
        self.status.set(
            f"Frame {self.index + 1}/{len(self.frames)} · {seconds:.2f}s · held={','.join(frame.held_actions) or 'none'} · "
            f"ranges={len(self.events)} · range-excluded={self.excluded_count} · "
            f"rejected operations={len(self.rejected_images)} · "
            f"range start={start_display} end={end_display}"
        )
        self._updating_slider = True
        self.position.set(self.index)
        self._updating_slider = False

    def _step(self, direction: int) -> None:
        self.playing = False
        self.index = max(0, min(len(self.frames) - 1, self.index + direction))
        self._render()

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        if self.playing:
            self._advance()

    def _advance(self) -> None:
        if not self.playing:
            return
        if self.index + 1 >= len(self.frames):
            self.playing = False
            return
        self.index += 1
        self._render()
        self.root.after(200, self._advance)

    def _collision_markers(self) -> list[dict[str, Any]]:
        return sorted(
            (item for item in active_exclusions(self.session_dir) if item.get("source") == "collision_hotkey"),
            key=lambda item: int(item.get("marker_ns") or item["start_ns"]),
        )

    def _prev_marker(self) -> None:
        markers = [item for item in self._collision_markers() if int(item.get("marker_ns", -1)) < self.frames[self.index].monotonic_ns]
        if markers:
            self._jump_ns(int(markers[-1]["marker_ns"]))

    def _next_marker(self) -> None:
        markers = [item for item in self._collision_markers() if int(item.get("marker_ns", 1 << 63)) > self.frames[self.index].monotonic_ns]
        if markers:
            self._jump_ns(int(markers[0]["marker_ns"]))

    def _jump_ns(self, timestamp_ns: int) -> None:
        self.index = min(range(len(self.frames)), key=lambda index: abs(self.frames[index].monotonic_ns - timestamp_ns))
        self._render()

    def _set_collision_window(self) -> None:
        timestamp = self.frames[self.index].monotonic_ns
        first = self.frames[0].monotonic_ns
        last = self.frames[-1].monotonic_ns
        self.mark_start_ns = max(first, timestamp - int(self.pre_seconds * 1_000_000_000))
        self.mark_end_ns = min(last + 1, timestamp + int(self.post_seconds * 1_000_000_000) + 1)
        self._render()

    def _set_start(self) -> None:
        self.mark_start_ns = self.frames[self.index].monotonic_ns
        self._render()

    def _set_end(self) -> None:
        self.mark_end_ns = self.frames[self.index].monotonic_ns + 1
        self._render()

    def _exclude_range(self) -> None:
        if self.mark_start_ns is None or self.mark_end_ns is None:
            self.messagebox.showinfo("Select range", "Set a range start and end on the timeline first.")
            return
        start, end = sorted((self.mark_start_ns, self.mark_end_ns))
        count = count_excluded_samples(self.session_dir, start, end)
        if not count:
            self.messagebox.showinfo("No samples", "No labeled samples fall inside this frame range.")
            return
        if not self.messagebox.askyesno("Exclude training samples", f"Exclude {count} sample(s) from training? Source images and manifest remain unchanged; this can be undone."):
            return
        add_exclusion(self.session_dir, start, end, source="review", reason="collision_review")
        self._refresh_annotations()
        self.mark_start_ns = self.mark_end_ns = None
        self._render()

    def _cancel_latest(self) -> None:
        active = active_exclusions(self.session_dir)
        if not active:
            return
        event = active[-1]
        if cancel_exclusion(self.session_dir, str(event["event_id"])):
            self._refresh_annotations()
            self._render()

    def run(self) -> None:
        self.root.mainloop()


@dataclass(frozen=True)
class SessionInfo:
    path: Path
    name: str
    modified: float
    total: int
    actions: dict[str, int]
    rejected: int
    capture_sources: dict[str, int]
    sizes: dict[str, int]


def list_sessions(data_root: str | Path) -> list[SessionInfo]:
    """Summarize collected sessions for the no-argument session picker."""
    root = Path(data_root) / "sessions"
    sessions: list[SessionInfo] = []
    if not root.is_dir():
        return sessions
    for manifest in root.glob("*/manifest.jsonl"):
        session_dir = manifest.parent
        rows = read_jsonl(manifest)
        actions: dict[str, int] = {}
        sources: dict[str, int] = {}
        sizes: dict[str, int] = {}
        for row in rows:
            action = str(row.get("action", ""))
            if action:
                actions[action] = actions.get(action, 0) + 1
            source = str(row.get("capture_source", "unknown"))
            sources[source] = sources.get(source, 0) + 1
            width, height = row.get("width"), row.get("height")
            if width and height:
                size = f"{width}x{height}"
                sizes[size] = sizes.get(size, 0) + 1
        sessions.append(
            SessionInfo(
                path=session_dir,
                name=session_dir.name,
                modified=manifest.stat().st_mtime,
                total=len(rows),
                actions=actions,
                rejected=len(rejected_sample_images(session_dir)),
                capture_sources=sources,
                sizes=sizes,
            )
        )
    sessions.sort(key=lambda item: item.modified, reverse=True)
    return sessions


class SampleReviewQueue:
    """Headless one-by-one review model for beginner-friendly keep/delete curation."""

    def __init__(
        self,
        session_dir: str | Path,
        include_idle: bool = False,
        only_rejected: bool = False,
        only_idle: bool = False,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.include_idle = include_idle or only_idle
        self.only_rejected = only_rejected
        self.only_idle = only_idle
        self.index = 0
        self.undo_stack: list[tuple[str, str]] = []
        self.reload()

    def reload(self) -> None:
        records = read_jsonl(self.session_dir / "manifest.jsonl")
        rejected = rejected_sample_images(self.session_dir)
        rows = []
        for row in records:
            image = row.get("image")
            action = str(row.get("action", ""))
            if not image or action not in ACTION_LABELS:
                continue
            is_idle = str(row.get("label_source", "keyboard")) == "idle"
            if is_idle and not self.include_idle:
                continue
            if self.only_idle and not is_idle:
                continue
            if self.only_rejected and str(image) not in rejected:
                continue
            rows.append(row)
        rows.sort(
            key=lambda row: int(row.get("frame_captured_ns", row.get("monotonic_ns", 0)))
        )
        self.rows = rows
        self.rejected = rejected
        self.index = min(self.index, max(0, len(rows) - 1))

    @property
    def total(self) -> int:
        return len(self.rows)

    def current(self) -> dict[str, Any] | None:
        if not self.rows:
            return None
        return self.rows[min(self.index, len(self.rows) - 1)]

    def current_rejected(self) -> bool:
        row = self.current()
        return bool(row and str(row.get("image")) in self.rejected)

    def next(self) -> None:
        if self.rows:
            self.index = min(len(self.rows) - 1, self.index + 1)

    def previous(self) -> None:
        if self.rows:
            self.index = max(0, self.index - 1)

    def reject_current(self) -> bool:
        row = self.current()
        if row is None:
            return False
        image = str(row["image"])
        if image not in self.rejected:
            reject_sample(self.session_dir, image)
            self.rejected.add(image)
            self.undo_stack.append(("reject", image))
        return True

    def keep_current(self) -> bool:
        row = self.current()
        if row is None:
            return False
        image = str(row["image"])
        if image in self.rejected:
            if restore_sample(self.session_dir, image):
                self.rejected.discard(image)
                self.undo_stack.append(("restore", image))
        return True

    def undo_last(self) -> bool:
        if not self.undo_stack:
            return False
        action, image = self.undo_stack.pop()
        if action == "reject":
            restore_sample(self.session_dir, image)
            self.rejected.discard(image)
        else:
            reject_sample(self.session_dir, image)
            self.rejected.add(image)
        for index, row in enumerate(self.rows):
            if str(row.get("image")) == image:
                self.index = index
                break
        return True

    def summary(self) -> dict[str, int]:
        return {
            "total": len(self.rows),
            "rejected": len(self.rejected),
            "kept": max(0, len(self.rows) - len(self.rejected)),
        }


class SessionReviewer:
    """Beginner-friendly one-card review: inspect image + action, then keep or delete."""

    def __init__(
        self,
        session_dir: str | Path,
        pre_seconds: float = 6.0,
        post_seconds: float = 3.0,
        root=None,
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk
        from PIL import Image, ImageOps, ImageTk

        self.tk = tk
        self.messagebox = messagebox
        self.session_dir = Path(session_dir)
        self.pre_seconds = max(0.0, pre_seconds)
        self.post_seconds = max(0.0, post_seconds)
        self.queue = SampleReviewQueue(self.session_dir)
        self.defaulted_to_idle = False
        if not self.queue.rows:
            self.queue = SampleReviewQueue(self.session_dir, include_idle=True)
            self.defaulted_to_idle = bool(self.queue.rows)
        if not self.queue.rows:
            raise ValueError(
                f"No labeled samples found in {self.session_dir}. "
                "Use the advanced timeline to review the full frame timeline instead."
            )
        self.root = root if root is not None else tk.Tk()
        self.root.title(f"Frame Curation — {self.session_dir.name}")
        _fit_window(self.root, 720, 780)
        self.root.minsize(560, 540)

        header = ttk.Frame(self.root)
        header.pack(side="top", fill="x", padx=16, pady=(12, 4))
        self.progress = tk.StringVar()
        ttk.Label(header, textvariable=self.progress, font=("Segoe UI", 13, "bold")).pack(side="left")
        self.summary = tk.StringVar()
        ttk.Label(header, textvariable=self.summary, font=("Segoe UI", 10)).pack(side="right")
        ttk.Label(
            self.root,
            text="Review keyboard demonstrations one card at a time. Auto-IDLE samples may contain "
                 "menus/loading/game-over screens; use the idle filter below to clean them separately.",
            foreground="#555555", wraplength=660,
        ).pack(side="top", fill="x", padx=16, pady=(0, 4))

        # Bottom controls are packed before the image so the Windows taskbar can never hide them.
        nav = ttk.Frame(self.root)
        nav.pack(side="bottom", fill="x", padx=16, pady=(4, 10))
        ttk.Button(nav, text="◀ PREV", command=self._previous).pack(side="left")
        ttk.Button(nav, text="NEXT ▶", command=self._next).pack(side="left", padx=8)
        ttk.Button(nav, text="ADVANCED: TIMELINE / COLLISION", command=self._open_timeline).pack(side="right")

        filters = ttk.Frame(self.root)
        filters.pack(side="bottom", fill="x", padx=16, pady=(2, 2))
        self.include_idle = tk.BooleanVar(value=self.defaulted_to_idle)
        ttk.Checkbutton(
            filters, text="Include auto-IDLE samples", variable=self.include_idle, command=self._apply_filters
        ).grid(row=0, column=0, sticky="w", padx=(0, 10))
        self.only_idle = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            filters, text="Only auto-IDLE (menus/loading)", variable=self.only_idle, command=self._apply_filters
        ).grid(row=0, column=1, sticky="w", padx=(0, 10))
        self.only_rejected = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            filters, text="Only rejected (restore)", variable=self.only_rejected, command=self._apply_filters
        ).grid(row=1, column=0, sticky="w", padx=(0, 10))

        buttons = ttk.Frame(self.root)
        buttons.pack(side="bottom", fill="x", padx=16, pady=(6, 4))
        tk.Button(
            buttons, text="✓ KEEP  (Enter)", font=("Segoe UI", 11, "bold"),
            bg="#2e7d32", fg="white", activebackground="#1b5e20", activeforeground="white",
            command=self._keep,
        ).pack(side="left", expand=True, fill="x", padx=4, ipady=7)
        tk.Button(
            buttons, text="✗ REJECT  (Delete)", font=("Segoe UI", 11, "bold"),
            bg="#c62828", fg="white", activebackground="#8e0000", activeforeground="white",
            command=self._reject,
        ).pack(side="left", expand=True, fill="x", padx=4, ipady=7)
        tk.Button(
            buttons, text="↶ UNDO  (Backspace)", font=("Segoe UI", 10),
            command=self._undo,
        ).pack(side="left", expand=True, fill="x", padx=4, ipady=7)

        self.rejected_hint = tk.StringVar()
        ttk.Label(
            self.root, textvariable=self.rejected_hint, font=("Segoe UI", 10), foreground="#c62828"
        ).pack(side="bottom", fill="x", padx=16)
        self.detail = tk.StringVar()
        ttk.Label(
            self.root, textvariable=self.detail, font=("Segoe UI", 10), wraplength=700
        ).pack(side="bottom", fill="x", padx=16)
        self.action_label = tk.Label(
            self.root, text="", font=("Segoe UI", 22, "bold"), fg="white",
            bg=ACTION_COLORS["nothing"], padx=16, pady=6,
        )
        self.action_label.pack(side="bottom", fill="x", padx=16, pady=(0, 4))

        self.image_label = ttk.Label(self.root, anchor="center")
        self.image_label.pack(side="top", fill="both", expand=True, padx=16, pady=4)
        self.photo = None

        self.root.bind("<Return>", lambda _event: self._keep())
        self.root.bind("<Delete>", lambda _event: self._reject())
        self.root.bind("<BackSpace>", lambda _event: self._undo())
        self.root.bind("<Left>", lambda _event: self._previous())
        self.root.bind("<Right>", lambda _event: self._next())
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self._render()

    def _render(self) -> None:
        from PIL import Image, ImageOps, ImageTk

        row = self.queue.current()
        if row is None:
            return
        image_path = self.session_dir / str(row["image"])
        window_width = self.root.winfo_width()
        window_height = self.root.winfo_height()
        max_width = 560 if window_width <= 1 else max(220, min(560, window_width - 60))
        max_height = 360 if window_height <= 1 else max(180, min(360, window_height - 380))
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image = ImageOps.contain(image, (max_width, max_height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo)

        action = str(row.get("action", "nothing"))
        self.action_label.configure(text=ACTION_LABELS.get(action, action), bg=ACTION_COLORS.get(action, "#455a64"))
        first_ns = int(self.queue.rows[0].get("frame_captured_ns", self.queue.rows[0].get("monotonic_ns", 0)))
        timestamp_ns = int(row.get("frame_captured_ns", row.get("monotonic_ns", first_ns)))
        seconds = max(0.0, (timestamp_ns - first_ns) / 1_000_000_000)
        source_label = "KEYBOARD" if str(row.get("label_source", "keyboard")) != "idle" else "AUTO-IDLE"
        self.progress.set(f"FRAME {self.queue.index + 1} / {self.queue.total}")
        summary = self.queue.summary()
        self.summary.set(f"REJECTED {summary['rejected']} · KEPT {summary['kept']}")
        idle_note = " · not gameplay? reject this frame" if source_label == "AUTO-IDLE" else ""
        self.detail.set(
            f"t={seconds:.2f}s · action={ACTION_LABELS.get(action, action)} · "
            f"key={str(row.get('key', '')).upper() or '-'} · source={source_label} · "
            f"capture={row.get('capture_source', 'adb')} · file={Path(str(row['image'])).name}{idle_note}"
        )
        if self.queue.index == self.queue.total - 1:
            self.progress.set(f"FRAME {self.queue.index + 1} / {self.queue.total} · LAST")
        self.rejected_hint.set(
            "Rejected — excluded from training. KEEP restores it."
            if self.queue.current_rejected() else ""
        )

    def _advance(self) -> None:
        self.queue.next()
        self._render()

    def _keep(self) -> None:
        self.queue.keep_current()
        self._advance()

    def _reject(self) -> None:
        self.queue.reject_current()
        self._advance()

    def _undo(self) -> None:
        if self.queue.undo_last():
            self._render()

    def _previous(self) -> None:
        self.queue.previous()
        self._render()

    def _next(self) -> None:
        self._advance()

    def _apply_filters(self) -> None:
        only_idle = bool(self.only_idle.get())
        only_rejected = bool(self.only_rejected.get())
        include_idle = bool(self.include_idle.get()) or only_idle
        if only_idle:
            only_rejected = False
            self.only_rejected.set(False)
        self.queue.include_idle = include_idle
        self.queue.only_idle = only_idle
        self.queue.only_rejected = only_rejected
        self.queue.index = 0
        self.queue.reload()
        if not self.queue.rows:
            self.messagebox.showinfo("No reviewable samples", "No samples match the current filters.")
            self.queue.only_idle = False
            self.queue.only_rejected = False
            self.only_idle.set(False)
            self.only_rejected.set(False)
            self.queue.include_idle = bool(self.include_idle.get())
            self.queue.reload()
        self._render()

    def _open_timeline(self) -> None:
        top = self.tk.Toplevel(self.root)
        TimelineReviewer(self.session_dir, self.pre_seconds, self.post_seconds, root=top)

    def run(self) -> None:
        self.root.mainloop()


class SessionPicker:
    """Session chooser so `python -m parkour_ai` needs no session argument."""

    def __init__(
        self,
        data_root: str | Path,
        pre_seconds: float = 6.0,
        post_seconds: float = 3.0,
        root=None,
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.tk = tk
        self.messagebox = messagebox
        self.data_root = Path(data_root)
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds
        self.root = root if root is not None else tk.Tk()
        self.root.title("Select Capture Session — Parkour Curation")
        _fit_window(self.root, 940, 430)
        self.root.minsize(680, 340)

        ttk.Label(
            self.root,
            text="Choose a capture session to curate. Keyboard demonstrations are reviewed one card at a time; "
                 "auto-IDLE samples can be filtered separately to remove menus, loading, and game-over screens.",
            wraplength=880,
        ).pack(fill="x", padx=14, pady=(10, 5))

        columns = ("session", "time", "samples", "actions", "source", "size", "rejected")
        frame = ttk.Frame(self.root)
        frame.pack(fill="both", expand=True, padx=14)
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=12, selectmode="browse")
        headings = {
            "session": "SESSION",
            "time": "CAPTURED",
            "samples": "SAMPLES",
            "actions": "ACTIONS",
            "source": "SOURCE",
            "size": "SIZE",
            "rejected": "REJECTED",
        }
        widths = {"session": 230, "time": 130, "samples": 70, "actions": 230, "source": 100, "size": 110, "rejected": 70}
        for name in columns:
            self.tree.heading(name, text=headings[name])
            self.tree.column(name, width=widths[name], anchor="w" if name in {"session", "actions"} else "center")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", lambda _event: self._open_review())

        buttons = ttk.Frame(self.root)
        buttons.pack(fill="x", padx=14, pady=10)
        ttk.Button(buttons, text="▤ OPEN SAMPLE REVIEW (recommended)", command=self._open_review).pack(side="left")
        ttk.Button(buttons, text="〰 OPEN TIMELINE", command=self._open_timeline).pack(side="left", padx=8)
        ttk.Button(buttons, text="↻ REFRESH", command=self._refresh).pack(side="left", padx=8)
        self.status = tk.StringVar()
        ttk.Label(buttons, textvariable=self.status, foreground="#555555").pack(side="right")
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self._refresh()

    def _refresh(self) -> None:
        self.sessions = list_sessions(self.data_root)
        self.tree.delete(*self.tree.get_children())
        for index, info in enumerate(self.sessions):
            actions = ", ".join(f"{name}:{count}" for name, count in sorted(info.actions.items()))
            sources = ", ".join(f"{name}:{count}" for name, count in sorted(info.capture_sources.items()))
            sizes = ", ".join(f"{name}:{count}" for name, count in sorted(info.sizes.items()))
            self.tree.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    info.name,
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(info.modified)),
                    info.total,
                    actions,
                    sources,
                    sizes,
                    info.rejected,
                ),
            )
        self.status.set(f"{len(self.sessions)} SESSIONS" if self.sessions else "NO CAPTURE SESSIONS YET")

    def _selected(self) -> SessionInfo | None:
        selection = self.tree.selection()
        if not selection:
            self.messagebox.showinfo("Select a session", "Select a session in the list first.")
            return None
        return self.sessions[int(selection[0])]

    def _open_review(self) -> None:
        info = self._selected()
        if info is None:
            return
        top = self.tk.Toplevel(self.root)
        SessionReviewer(info.path, self.pre_seconds, self.post_seconds, root=top)

    def _open_timeline(self) -> None:
        info = self._selected()
        if info is None:
            return
        top = self.tk.Toplevel(self.root)
        TimelineReviewer(info.path, self.pre_seconds, self.post_seconds, root=top)

    def run(self) -> None:
        self.root.mainloop()


def open_session_picker(
    data_root: str | Path, pre_seconds: float = 6.0, post_seconds: float = 3.0
) -> None:
    SessionPicker(data_root, pre_seconds, post_seconds).run()


def open_session_review(session_dir: str | Path, pre_seconds: float = 6.0, post_seconds: float = 3.0) -> None:
    SessionReviewer(session_dir, pre_seconds, post_seconds).run()


def open_timeline_review(session_dir: str | Path, pre_seconds: float = 6.0, post_seconds: float = 3.0) -> None:
    TimelineReviewer(session_dir, pre_seconds, post_seconds).run()
