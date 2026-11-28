from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PIL import Image

import pytest

from parkour_ai import play


class FakeDevice:
    def __init__(self) -> None:
        self.swipes: list[str] = []

    def screenshot(self) -> Image.Image:
        return Image.new("RGB", (64, 64))

    def swipe(self, direction: str, settings: dict) -> None:
        self.swipes.append(direction)


class OneIteration:
    def __init__(self) -> None:
        self.calls = 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.calls > 1


def _fake_model(_path: str | Path, device_name: str | None = None):
    return object(), {"actions": ["left", "right", "jump", "slide", "nothing"], "image_size": 64}, "cpu"


def test_dry_run_never_sends_swipe(monkeypatch, tmp_path: Path) -> None:
    device = FakeDevice()
    monkeypatch.setattr(play, "load_model", _fake_model)
    monkeypatch.setattr(play, "predict_image", lambda *args: ("left", 0.99))
    monkeypatch.setattr(play.time, "sleep", lambda _: None)

    play.run_policy(
        device=device,  # type: ignore[arg-type]
        model_path="model.pt",
        target_window_title="MuMu",
        capture_region=None,
        action_settings={},
        execute=False,
        stop_event=OneIteration(),
        focus_check=lambda _: True,
    )
    assert device.swipes == []


def test_execute_sends_at_most_once_on_first_prediction(monkeypatch, tmp_path: Path) -> None:
    device = FakeDevice()
    monkeypatch.setattr(play, "load_model", _fake_model)
    monkeypatch.setattr(play, "predict_image", lambda *args: ("jump", 0.99))
    monkeypatch.setattr(play.time, "sleep", lambda _: None)

    play.run_policy(
        device=device,  # type: ignore[arg-type]
        model_path="model.pt",
        target_window_title="MuMu",
        capture_region=None,
        action_settings={"swipe_duration_ms": 120},
        execute=True,
        stop_event=OneIteration(),
        focus_check=lambda _: True,
    )
    assert device.swipes == ["jump"]


def test_observation_source_mismatch_is_rejected(monkeypatch, tmp_path: Path) -> None:
    def fake_model(_path, device_name=None):
        return object(), {
            "actions": ["left", "right", "jump", "slide", "nothing"],
            "image_size": 64,
            "observation_sources": ["adb"],
        }, "cpu"

    monkeypatch.setattr(play, "load_model", fake_model)
    with pytest.raises(ValueError, match="Observation source mismatch"):
        play.run_policy(
            device=FakeDevice(),  # type: ignore[arg-type]
            model_path="model.pt",
            target_window_title="MuMu",
            capture_region=None,
            action_settings={},
            execute=False,
            stop_event=OneIteration(),
            focus_check=lambda _: True,
            observation_source="window",
        )


def test_observation_source_mismatch_can_be_overridden(monkeypatch, tmp_path: Path) -> None:
    def fake_model(_path, device_name=None):
        return object(), {
            "actions": ["left", "right", "jump", "slide", "nothing"],
            "image_size": 64,
            "observation_sources": ["adb"],
        }, "cpu"

    monkeypatch.setattr(play, "load_model", fake_model)
    monkeypatch.setattr(play, "predict_image", lambda *args: ("nothing", 0.99))
    record = play.run_policy(
        device=FakeDevice(),  # type: ignore[arg-type]
        model_path="model.pt",
        target_window_title="MuMu",
        capture_region=None,
        action_settings={},
        execute=False,
        stop_event=OneIteration(),
        focus_check=lambda _: True,
        observation_source="window",
        allow_observation_mismatch=True,
    )
    assert record["end_reason"] == "stopped"


def test_background_play_sends_without_foreground(monkeypatch, tmp_path: Path) -> None:
    device = FakeDevice()
    monkeypatch.setattr(play, "load_model", _fake_model)
    monkeypatch.setattr(play, "predict_image", lambda *args: ("jump", 0.99))
    monkeypatch.setattr(play.time, "sleep", lambda _: None)

    play.run_policy(
        device=device,  # type: ignore[arg-type]
        model_path="model.pt",
        target_window_title="MuMu",
        capture_region=None,
        action_settings={},
        execute=True,
        stop_event=OneIteration(),
        focus_check=lambda _: False,
        require_foreground=False,
    )
    assert device.swipes == ["jump"]


def test_execute_rechecks_focus_before_swipe(monkeypatch: Any, tmp_path: Path) -> None:
    device = FakeDevice()
    focus_values = iter([True, False])
    monkeypatch.setattr(play, "load_model", _fake_model)
    monkeypatch.setattr(play, "predict_image", lambda *args: ("right", 0.99))
    monkeypatch.setattr(play.time, "sleep", lambda _: None)

    play.run_policy(
        device=device,  # type: ignore[arg-type]
        model_path="model.pt",
        target_window_title="MuMu",
        capture_region=None,
        action_settings={},
        execute=True,
        stop_event=OneIteration(),
        focus_check=lambda _: next(focus_values),
    )
    assert device.swipes == []
