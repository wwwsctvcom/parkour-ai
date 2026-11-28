"""Keyboard control provider that replays actions through MuMu's key mapping."""

from __future__ import annotations

import time
from typing import Any

from parkour_ai.window import focus_window

ACTION_KEYS = {"left": "a", "right": "d", "jump": "w", "slide": "s"}


class KeyboardDevice:
    """Send the same keys used during demonstration to the focused MuMu window."""

    def __init__(self, settings: dict[str, Any] | None = None, target_window_title: str = "MuMu") -> None:
        settings = settings or {}
        self.settings = settings
        self.target_window_title = target_window_title
        mapping = settings.get("keys") or ACTION_KEYS
        self.keys = {str(action): str(key) for action, key in mapping.items()}
        invalid = [action for action in ACTION_KEYS if action not in self.keys]
        if invalid:
            raise ValueError(f"device.keyboard.keys is missing actions: {invalid}")
        self.hold_ms = int(settings.get("hold_ms", 30))
        if not 5 <= self.hold_ms <= 200:
            raise ValueError("device.keyboard.hold_ms must be between 5 and 200")
        self._controller = None

    def connect(self) -> None:
        """Keyboard control requires MuMu to own OS focus."""
        if not focus_window(self.target_window_title):
            raise RuntimeError(
                f"Could not focus {self.target_window_title!r}; keyboard control requires the MuMu window."
            )

    def _keyboard(self):
        if self._controller is None:
            try:
                from pynput.keyboard import Controller
            except ImportError as exc:
                raise RuntimeError("Install pynput for keyboard control: pip install pynput") from exc
            self._controller = Controller()
        return self._controller

    def swipe(self, direction: str, settings: dict[str, float | int]) -> None:
        if direction not in self.keys:
            raise ValueError(f"Unsupported action {direction!r}")
        keyboard = self._keyboard()
        key = self.keys[direction]
        keyboard.press(key)
        try:
            hold_ms = int(settings.get("keyboard_hold_ms", self.hold_ms))
            time.sleep(max(0.005, min(0.2, hold_ms / 1000)))
        finally:
            keyboard.release(key)

    def close(self) -> None:
        self._controller = None
