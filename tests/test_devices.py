from __future__ import annotations

import pytest

from parkour_ai.device import create_device
from parkour_ai.device.keyboard import KeyboardDevice
from parkour_ai.device.maatouch import MaaTouchDevice
from parkour_ai.device.scrcpy import ScrcpyDevice


def test_default_device_provider_is_single_adb(monkeypatch) -> None:
    import parkour_ai.device as device_module

    class FakeAdb:
        def __init__(self, *args):
            self.connected = False
        def connect(self):
            self.connected = True
    monkeypatch.setattr(device_module, "AdbDevice", FakeAdb)
    capture, control = create_device({"adb": {"path": "adb", "serial": None}, "device": {}})
    capture.connect()
    assert capture is control
    assert capture.connected


def test_optional_providers_require_fixed_serial() -> None:
    with pytest.raises(ValueError, match="Set adb.serial"):
        create_device({"adb": {"serial": None}, "device": {"screenshot": "scrcpy"}})


def test_scrcpy_control_requires_explicit_selection(monkeypatch) -> None:
    class FakeAdb:
        def __init__(self, *args):
            self.serial = None
        def connect(self):
            self.serial = "emu-1"
    monkeypatch.setattr("parkour_ai.device.AdbDevice", FakeAdb)
    capture, control = create_device({"adb": {"serial": "emu-1"}, "device": {"screenshot": "scrcpy", "control": "scrcpy", "scrcpy": {}}})
    assert isinstance(capture, ScrcpyDevice)
    assert control is capture


def test_window_capture_provider_can_use_adb_control_without_serial(monkeypatch) -> None:
    import parkour_ai.device.window_capture as window_module

    class FakeWindow:
        def __init__(self, title, settings=None):
            self.title = title
            self.settings = settings or {}
        def connect(self):
            return None

    monkeypatch.setattr(window_module, "WindowCaptureDevice", FakeWindow)
    capture, control = create_device(
        {
            "adb": {"serial": None},
            "game": {"target_window_title": "MuMu"},
            "device": {"screenshot": "window", "control": "adb"},
        }
    )
    assert isinstance(capture, FakeWindow)
    assert capture.title == "MuMu"
    assert not isinstance(control, FakeWindow)


def test_maatouch_class_uses_configured_binary() -> None:
    class FakeAdb:
        pass
    adapter = MaaTouchDevice(FakeAdb(), {"binary": "maatouch.apk"})
    assert str(adapter.binary) == "maatouch.apk"
    assert adapter.remote_path == "/data/local/tmp/maatouch"


def test_maatouch_uses_device_pixels_without_extra_scaling() -> None:
    class FakeAdb:
        pass

    adapter = MaaTouchDevice(FakeAdb(), {})
    adapter._dimensions = (1080, 1920)
    settings = {
        "swipe_duration_ms": 170,
        "horizontal_start_x": 0.68,
        "horizontal_end_x": 0.32,
        "vertical_start_y": 0.78,
        "vertical_end_y": 0.32,
        "swipe_x": 0.50,
    }
    assert adapter._swipe_points("left", settings) == (734, 1498, 346, 1498, 170)
    assert adapter._swipe_points("jump", settings) == (540, 1498, 540, 614, 170)
    with pytest.raises(ValueError, match="normalized fractions"):
        adapter._swipe_points("left", {**settings, "swipe_x": 0.99})


def test_keyboard_device_replays_mapped_keys(monkeypatch) -> None:
    from parkour_ai.device import keyboard as keyboard_module

    events: list[tuple[str, str]] = []

    class FakeController:
        def press(self, key: str) -> None:
            events.append(("press", key))

        def release(self, key: str) -> None:
            events.append(("release", key))

    monkeypatch.setattr(keyboard_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(keyboard_module, "focus_window", lambda _: True)
    adapter = KeyboardDevice({"hold_ms": 30}, "MuMu")
    adapter._controller = FakeController()
    adapter.connect()
    adapter.swipe("left", {})
    adapter.swipe("jump", {"keyboard_hold_ms": 10})
    assert events == [
        ("press", "a"),
        ("release", "a"),
        ("press", "w"),
        ("release", "w"),
    ]


# --- scrcpy protocol ---

import struct

from parkour_ai.device.scrcpy import ScrcpyDevice


class FakeSocket:
    def __init__(self) -> None:
        self.packets: list[bytes] = []

    def sendall(self, data: bytes) -> None:
        self.packets.append(data)

    def close(self) -> None:
        return None


class ScrcpyFakeAdb:
    pass


def _device(version: str) -> ScrcpyDevice:
    device = ScrcpyDevice(ScrcpyFakeAdb(), {"server_version": version})  # type: ignore[arg-type]
    device._resolution = (404, 720)
    device._control = FakeSocket()  # type: ignore[assignment]
    return device


def test_scrcpy_v5_touch_packet_includes_buttons() -> None:
    device = _device("5.0.1")
    device._send_touch(0, 100, 200)
    packet = device._control.packets[0]  # type: ignore[union-attr]
    assert len(packet) == 32
    event_type, action, pointer, x, y, width, height, pressure, action_button, buttons = struct.unpack(
        ">BBqiiHHHii", packet
    )
    assert (event_type, action, pointer) == (2, 0, 0)
    assert (x, y, width, height) == (100, 200, 404, 720)
    assert pressure == 0xFFFF
    assert (action_button, buttons) == (0, 0)


def test_scrcpy_v120_touch_packet_stays_legacy() -> None:
    device = _device("1.20")
    device._send_touch(1, 50, 60)
    packet = device._control.packets[0]  # type: ignore[union-attr]
    assert len(packet) == 28
