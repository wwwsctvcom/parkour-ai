"""Emulator screenshot and touch-control providers."""

from parkour_ai.device.adb import AdbDevice


def create_device(config: dict):
    """Build separate capture/input providers while preserving ADB as default."""
    adb_settings = config.get("adb", {})
    io_settings = config.get("device", {})
    serial = adb_settings.get("serial")
    screenshot_name = io_settings.get("screenshot", "adb").casefold()
    control_name = io_settings.get("control", "adb").casefold()
    if not serial and (screenshot_name == "scrcpy" or control_name in {"scrcpy", "maatouch"}):
        raise ValueError("Set adb.serial for scrcpy/MaaTouch providers so they target one explicit MuMu instance.")
    adb = AdbDevice(adb_settings.get("path", "adb"), serial)
    capture = adb
    if screenshot_name == "scrcpy":
        from parkour_ai.device.scrcpy import ScrcpyDevice

        capture = ScrcpyDevice(adb, io_settings.get("scrcpy", {}))
    elif screenshot_name == "window":
        from parkour_ai.device.window_capture import WindowCaptureDevice

        capture = WindowCaptureDevice(
            str(config.get("game", {}).get("target_window_title", "")),
            io_settings.get("window", {}),
        )
    elif screenshot_name != "adb":
        raise ValueError(f"Unsupported screenshot provider: {screenshot_name!r}")

    control = adb
    if control_name == "maatouch":
        from parkour_ai.device.maatouch import MaaTouchDevice

        control = MaaTouchDevice(adb, io_settings.get("maatouch", {}))
    elif control_name == "scrcpy":
        if screenshot_name != "scrcpy":
            from parkour_ai.device.scrcpy import ScrcpyDevice

            control = ScrcpyDevice(adb, io_settings.get("scrcpy", {}))
        else:
            control = capture
    elif control_name == "keyboard":
        from parkour_ai.device.keyboard import KeyboardDevice

        control = KeyboardDevice(
            io_settings.get("keyboard", {}),
            str(config.get("game", {}).get("target_window_title", "MuMu")),
        )
    elif control_name != "adb":
        raise ValueError(f"Unsupported control provider: {control_name!r}")
    return capture, control
