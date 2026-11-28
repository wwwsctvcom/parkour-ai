"""Small, explicit ADB adapter for MuMu screenshots and swipe actions."""

from __future__ import annotations

import io
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image


@dataclass(frozen=True)
class AndroidDevice:
    serial: str
    status: str
    details: str


class AdbDevice:
    """Run bounded ADB commands against exactly one online Android device."""

    def __init__(
        self,
        adb_path: str | Path = "adb",
        serial: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.adb_path = str(adb_path)
        self.requested_serial = serial.strip() if serial else None
        self.timeout_seconds = timeout_seconds
        self.serial: str | None = None
        self._screen_size: tuple[int, int] | None = None

    def _run(self, args: Sequence[str], timeout: float | None = None) -> bytes:
        command = [self.adb_path, *args]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout or self.timeout_seconds,
                check=False,
                creationflags=creationflags,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"ADB executable not found: {self.adb_path!r}. Set adb.path in config.example.yaml "
                "or add MuMu's adb.exe to PATH."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"ADB command timed out after {exc.timeout}s: {command!r}") from exc

        if result.returncode:
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ADB command failed ({result.returncode}): {stderr or command!r}")
        return result.stdout

    def list_devices(self) -> list[AndroidDevice]:
        """Return all device rows reported by `adb devices -l`."""
        output = self._run(["devices", "-l"]).decode("utf-8", errors="replace")
        devices: list[AndroidDevice] = []
        for line in output.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2:
                devices.append(AndroidDevice(parts[0], parts[1], " ".join(parts[2:])))
        return devices

    def connect(self) -> AndroidDevice:
        """Select the explicitly configured device or require exactly one online device."""
        devices = self.list_devices()
        online = [device for device in devices if device.status == "device"]

        if self.requested_serial:
            selected = next((item for item in online if item.serial == self.requested_serial), None)
            if selected is None:
                statuses = ", ".join(f"{item.serial} ({item.status})" for item in devices) or "none"
                raise RuntimeError(
                    f"Configured ADB serial {self.requested_serial!r} is not online. Devices: {statuses}"
                )
        elif len(online) == 1:
            selected = online[0]
        elif not online:
            statuses = ", ".join(f"{item.serial} ({item.status})" for item in devices) or "none"
            raise RuntimeError(
                "No online ADB device found. Start MuMu, enable its ADB connection, and check `adb devices`. "
                f"Reported devices: {statuses}"
            )
        else:
            serials = ", ".join(item.serial for item in online)
            raise RuntimeError(
                f"Multiple ADB devices are online ({serials}); set adb.serial in config to select one."
            )

        self.serial = selected.serial
        self._screen_size = None
        return selected

    def _ensure_connected(self) -> str:
        if not self.serial:
            self.connect()
        assert self.serial is not None
        return self.serial

    def _device_run(self, *args: str, timeout: float | None = None) -> bytes:
        return self._run(["-s", self._ensure_connected(), *args], timeout=timeout)

    def screen_size(self) -> tuple[int, int]:
        """Return the emulator's physical display size as (width, height)."""
        if self._screen_size is None:
            output = self._device_run("shell", "wm", "size").decode("utf-8", errors="replace")
            dimensions: tuple[int, int] | None = None
            for line in output.splitlines():
                if "Physical size:" in line or "Override size:" in line:
                    value = line.rsplit(":", 1)[-1].strip().split("x")
                    if len(value) == 2:
                        try:
                            dimensions = (int(value[0]), int(value[1]))
                        except ValueError:
                            continue
            if dimensions is None or min(dimensions) <= 0:
                raise RuntimeError(f"Could not parse emulator display size from ADB output: {output!r}")
            self._screen_size = dimensions
        return self._screen_size

    def screenshot(self) -> Image.Image:
        """Capture the emulator display and return a decoded RGB PIL image."""
        raw = self._device_run("exec-out", "screencap", "-p", timeout=max(self.timeout_seconds, 20.0))
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            preview = raw[:120].decode("utf-8", errors="replace")
            raise RuntimeError(f"ADB screencap did not return a PNG image: {preview!r}")
        try:
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                return image.convert("RGB")
        except Exception as exc:
            raise RuntimeError("Could not decode the MuMu screenshot returned by ADB.") from exc

    def tap(self, x_fraction: float = 0.5, y_fraction: float = 0.5) -> None:
        """Send one normalized tap, used only for an explicitly configured reset sequence."""
        if not 0.0 <= x_fraction <= 1.0 or not 0.0 <= y_fraction <= 1.0:
            raise ValueError("tap coordinates must be normalized between 0 and 1")
        width, height = self.screen_size()
        self._device_run(
            "shell",
            "input",
            "tap",
            str(round(x_fraction * width)),
            str(round(y_fraction * height)),
        )

    def keyevent(self, keycode: int) -> None:
        """Send one Android key event (used for a cautiously configured UI reset)."""
        if not 1 <= int(keycode) <= 300:
            raise ValueError("invalid Android keycode")
        self._device_run("shell", "input", "keyevent", str(int(keycode)))

    def swipe(self, direction: str, settings: dict[str, float | int]) -> None:
        """Send a single directional swipe using normalized screen coordinates."""
        if direction not in {"left", "right", "jump", "slide"}:
            raise ValueError(f"Unsupported swipe action: {direction!r}")
        width, height = self.screen_size()
        x_center = float(settings.get("swipe_x", 0.5))
        y_start = float(settings.get("vertical_start_y", 0.78))
        y_end = float(settings.get("vertical_end_y", 0.32))
        x_start = float(settings.get("horizontal_start_x", 0.68))
        x_end = float(settings.get("horizontal_end_x", 0.32))
        duration = int(settings.get("swipe_duration_ms", 170))
        if duration < 50 or duration > 1500:
            raise ValueError("swipe_duration_ms must be between 50 and 1500.")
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

        coordinates = [
            str(round(start[0] * width)),
            str(round(start[1] * height)),
            str(round(end[0] * width)),
            str(round(end[1] * height)),
            str(duration),
        ]
        self._device_run("shell", "input", "swipe", *coordinates)
