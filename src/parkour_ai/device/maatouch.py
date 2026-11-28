"""Optional MaaTouch device-side streaming input provider."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

from parkour_ai.device.adb import AdbDevice


class MaaTouchDevice:
    def __init__(self, adb: AdbDevice, settings: dict[str, Any]) -> None:
        self.adb = adb
        self.settings = settings
        self.binary = Path(settings.get("binary", "vendor/runtime/maatouch/maatouch"))
        self.remote_path = str(settings.get("remote_path", "/data/local/tmp/maatouch"))
        self._stream_holder = None
        self._stream: socket.socket | None = None
        self._dimensions = (0, 0)

    @property
    def serial(self) -> str:
        return self.adb._ensure_connected()

    def connect(self) -> None:
        if self._stream is not None:
            return
        if not self.binary.is_file():
            raise FileNotFoundError(f"MaaTouch APK not found: {self.binary}")
        self.adb._device_run("push", str(self.binary), self.remote_path)
        self.adb._device_run("shell", "chmod", "755", self.remote_path)
        from adbutils import adb

        device = adb.device(serial=self.serial)
        holder = device.shell(
            [f"CLASSPATH={self.remote_path}", "app_process", "/", "com.shxyke.MaaTouch.App"],
            stream=True,
        )
        self._stream_holder = holder
        self._stream = holder.conn
        self._stream.settimeout(8)
        greeting = self._readline()
        if greeting == "Aborted":
            self.close()
            raise RuntimeError("MaaTouch device server rejected startup")
        if greeting.startswith("v "):
            greeting = self._readline()
        parts = greeting.split()
        if len(parts) < 5 or parts[0] != "^":
            self.close()
            raise RuntimeError(f"Unexpected MaaTouch handshake header: {greeting!r}")
        try:
            self._dimensions = (int(parts[2]), int(parts[3]))
        except ValueError as exc:
            self.close()
            raise RuntimeError(f"Unexpected MaaTouch dimensions: {greeting!r}") from exc
        pid_line = self._readline()
        if not pid_line.startswith("$"):
            self.close()
            raise RuntimeError(f"Unexpected MaaTouch process greeting: {pid_line!r}")

    def _readline(self) -> str:
        if self._stream is None:
            raise RuntimeError("MaaTouch stream is not connected")
        result = bytearray()
        while len(result) < 4096:
            value = self._stream.recv(1)
            if not value:
                raise ConnectionError("MaaTouch stream closed during handshake")
            if value == b"\n":
                break
            result.extend(value)
        return result.decode("utf-8", errors="replace").strip()

    def _swipe_points(
        self, direction: str, settings: dict[str, float | int]
    ) -> tuple[int, int, int, int, int]:
        if direction not in {"left", "right", "jump", "slide"}:
            raise ValueError(f"Unsupported action {direction!r}")
        x_center = float(settings.get("swipe_x", 0.5))
        y_start = float(settings.get("vertical_start_y", 0.78))
        y_end = float(settings.get("vertical_end_y", 0.32))
        x_start = float(settings.get("horizontal_start_x", 0.68))
        x_end = float(settings.get("horizontal_end_x", 0.32))
        fractions = (x_center, y_start, y_end, x_start, x_end)
        if any(value < 0.05 or value > 0.95 for value in fractions):
            raise ValueError("Swipe coordinates must be normalized fractions between 0.05 and 0.95.")
        if direction == "left":
            start, end = (x_start, y_start), (x_end, y_start)
        elif direction == "right":
            start, end = (x_end, y_start), (x_start, y_start)
        elif direction == "jump":
            start, end = (x_center, y_start), (x_center, y_end)
        else:
            start, end = (x_center, y_end), (x_center, y_start)
        max_x, max_y = self._dimensions
        if max_x <= 0 or max_y <= 0:
            max_x, max_y = self.adb.screen_size()
        sx, sy = round(start[0] * max_x), round(start[1] * max_y)
        ex, ey = round(end[0] * max_x), round(end[1] * max_y)
        duration = max(50, min(1500, int(settings.get("swipe_duration_ms", 170))))
        return sx, sy, ex, ey, duration

    def swipe(self, direction: str, settings: dict[str, float | int]) -> None:
        self.connect()
        sx, sy, ex, ey, duration = self._swipe_points(direction, settings)
        # Use the documented minitouch wire protocol; preserve down/move/up lifecycle.
        midpoint_x, midpoint_y = (sx + ex) // 2, (sy + ey) // 2
        commands = (
            f"d 0 {sx} {sy} 50\nc\nw {duration // 3}\n"
            f"m 0 {midpoint_x} {midpoint_y} 50\nc\nw {duration // 3}\n"
            f"m 0 {ex} {ey} 50\nc\nw {duration - 2 * (duration // 3)}\n"
            "u 0\nc\n"
        )
        assert self._stream is not None
        self._stream.sendall(commands.encode("utf-8"))

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                pass
        if self._stream_holder is not None:
            try:
                self._stream_holder.close()
            except Exception:
                pass
        self._stream = self._stream_holder = None
