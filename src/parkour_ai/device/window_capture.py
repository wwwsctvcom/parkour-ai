"""Fast Windows client-area capture for the MuMu window (PrintWindow)."""

from __future__ import annotations

import ctypes
import sys
from typing import Any

from PIL import Image


class WindowCaptureDevice:
    """Capture-only provider; controls remain ADB/scrcpy/MaaTouch."""

    def __init__(self, title_fragment: str, settings: dict[str, Any] | None = None) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Window capture is only supported on Windows.")
        fragment = str(title_fragment).strip()
        if not fragment:
            raise ValueError("Window capture requires game.target_window_title.")
        self.title_fragment = fragment
        self.settings = settings or {}
        self.explicit_title = str(self.settings.get("title") or "").strip()
        self.match_title = self.explicit_title or fragment
        self.explicit_hwnd = int(str(self.settings["hwnd"]), 0) if self.settings.get("hwnd") not in (None, "") else None
        self.render_child_class = str(self.settings.get("render_child_class", "nemuwin")).casefold()
        self.require_render_child = bool(self.settings.get("require_render_child", True))
        expected_aspect = self.settings.get("expected_aspect", 9 / 16)
        self.expected_aspect = float(expected_aspect) if expected_aspect not in (None, "", "none") else None
        self.aspect_tolerance = float(self.settings.get("aspect_tolerance", 0.08))
        self._hwnd: int | None = None
        self._child: int | None = None
        self._size: tuple[int, int] | None = None
        self._window_title = ""
        self._window_class = ""

    @staticmethod
    def _win32():
        try:
            import win32gui
            import win32ui
        except ImportError as exc:
            raise RuntimeError("Install pywin32 to use window capture.") from exc
        return win32gui, win32ui

    def _find_window(self) -> int:
        win32gui, _ = self._win32()
        if self.explicit_hwnd is not None:
            if not win32gui.IsWindow(self.explicit_hwnd):
                raise RuntimeError(f"Configured device.window.hwnd=0x{self.explicit_hwnd:X} is not a valid window.")
            self._window_title = win32gui.GetWindowText(self.explicit_hwnd)
            self._window_class = win32gui.GetClassName(self.explicit_hwnd)
            return self.explicit_hwnd

        candidates: list[tuple[bool, int, int, str]] = []
        needle = self.match_title.casefold()

        def visit(hwnd: int, _param) -> None:
            if not win32gui.IsWindowVisible(hwnd):
                return
            title = win32gui.GetWindowText(hwnd)
            if needle not in title.casefold():
                return
            try:
                left, top, right, bottom = win32gui.GetClientRect(hwnd)
            except Exception:
                return
            width, height = right - left, bottom - top
            if width < 160 or height < 160:
                return
            has_render_child = self._find_render_child(hwnd) is not None
            candidates.append((has_render_child, width * height, hwnd, title))

        win32gui.EnumWindows(visit, None)
        if not candidates:
            raise RuntimeError(
                f"MuMu window matching {self.match_title!r} was not found. "
                "Start MuMu and set game.target_window_title or device.window.title correctly."
            )
        exact = [item for item in candidates if item[3].strip().casefold() == needle]
        game_windows = [item for item in candidates if item[0]]
        pool = exact or game_windows or candidates
        if len(pool) > 1 and all(item[0] for item in pool) and not exact:
            choices = ", ".join(f"{title!r} (hwnd=0x{hwnd:X})" for _flag, _area, hwnd, title in pool)
            raise RuntimeError(
                f"Multiple MuMu game windows matched {self.match_title!r}: {choices}. "
                "Set device.window.title to the exact title or device.window.hwnd explicitly."
            )
        pool.sort(key=lambda item: (item[0], item[3].strip().casefold() == needle, item[1]), reverse=True)
        selected = pool[0]
        self._window_title = selected[3]
        self._window_class = win32gui.GetClassName(selected[2])
        return selected[2]

    def _find_render_child(self, hwnd: int) -> int | None:
        """Return MuMu's pure game display child (class `nemuwin`), excluding toolbars/title bar."""
        win32gui, _ = self._win32()
        found: list[tuple[int, int, str]] = []

        def visit(child: int, _param) -> None:
            child_class = win32gui.GetClassName(child)
            if child_class.casefold() != self.render_child_class:
                return
            try:
                left, top, right, bottom = win32gui.GetClientRect(child)
            except Exception:
                return
            width, height = right - left, bottom - top
            if width >= 160 and height >= 160:
                found.append((width * height, child, child_class))

        try:
            win32gui.EnumChildWindows(hwnd, visit, None)
        except Exception:
            return None
        return max(found)[1] if found else None

    def describe(self) -> str:
        """Human-readable selected window/render surface for `check` diagnostics."""
        self._ensure()
        return (
            f"window={self._window_title!r} hwnd=0x{(self._hwnd or 0):X} "
            f"render_child={self.render_child_class!r} hwnd=0x{(self._child or 0):X} "
            f"size={self.screen_size()[0]}x{self.screen_size()[1]}"
        )

    def connect(self) -> None:
        win32gui, _ = self._win32()
        self._hwnd = self._find_window()
        if win32gui.IsIconic(self._hwnd):
            raise RuntimeError("MuMu window is minimized; restore it before using window capture.")
        self._child = self._find_render_child(self._hwnd)
        self._require_game_surface()
        self._size = self._target_size()
        self._validate_aspect(*self._size)
        image = self.screenshot()
        if not image.getextrema() or all(low == high == 0 for low, high in image.getextrema()):
            raise RuntimeError(
                "Window capture returned a black frame. Restore/maximize the MuMu window or use ADB capture."
            )

    def _require_game_surface(self) -> None:
        if self._child is None and self.require_render_child:
            raise RuntimeError(
                f"MuMu window {self._window_title!r} has no {self.render_child_class!r} game display child. "
                "Set device.window.title/hwnd to the device window (not the MuMu launcher), or set "
                "device.window.require_render_child: false to capture the client area."
            )

    def _validate_aspect(self, width: int, height: int) -> None:
        if self.expected_aspect is None or height <= 0:
            return
        actual = width / height
        if abs(actual - self.expected_aspect) > self.aspect_tolerance:
            raise RuntimeError(
                f"Captured surface is {width}x{height} (aspect {actual:.3f}), not the expected "
                f"{self.expected_aspect:.3f}±{self.aspect_tolerance:.3f} game aspect. "
                "Check device.window.title/hwnd; set expected_aspect: null only if the game is not portrait."
            )

    def _ensure(self) -> int:
        if self._hwnd is None:
            self.connect()
        assert self._hwnd is not None
        win32gui, _ = self._win32()
        if win32gui.IsIconic(self._hwnd):
            raise RuntimeError("MuMu window is minimized; restore it before using window capture.")
        if self._child is None or not win32gui.IsWindow(self._child):
            self._child = self._find_render_child(self._hwnd)
        self._require_game_surface()
        return self._hwnd

    def _target_size(self) -> tuple[int, int]:
        win32gui, _ = self._win32()
        hwnd = self._child if self._child is not None else self._hwnd
        assert hwnd is not None
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        return (right - left, bottom - top)

    def screen_size(self) -> tuple[int, int]:
        self._ensure()
        self._size = self._target_size()
        self._validate_aspect(*self._size)
        return self._size

    def screenshot(self) -> Image.Image:
        win32gui, win32ui = self._win32()
        hwnd = self._ensure()
        window_left, window_top, window_right, window_bottom = win32gui.GetWindowRect(hwnd)
        window_width = window_right - window_left
        window_height = window_bottom - window_top
        if window_width <= 0 or window_height <= 0:
            raise RuntimeError("MuMu window is minimized or has no visible area.")

        # The top-level window also contains the title bar and MuMu's side/bottom toolbar.
        # Capture the whole window and crop to the `nemuwin` render surface, which is the game only.
        target = self._child if self._child is not None else hwnd
        client_left, client_top, client_right, client_bottom = win32gui.GetClientRect(target)
        client_width = client_right - client_left
        client_height = client_bottom - client_top
        if client_width <= 0 or client_height <= 0:
            raise RuntimeError("MuMu render surface has no visible area.")
        self._validate_aspect(client_width, client_height)
        screen_x, screen_y = win32gui.ClientToScreen(target, (0, 0))
        offset_x = screen_x - window_left
        offset_y = screen_y - window_top
        if (
            offset_x < 0
            or offset_y < 0
            or offset_x + client_width > window_width
            or offset_y + client_height > window_height
        ):
            raise RuntimeError("Could not locate the MuMu game display inside its window.")

        window_dc = win32gui.GetWindowDC(hwnd)
        source_dc = win32ui.CreateDCFromHandle(window_dc)
        memory_dc = source_dc.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        try:
            bitmap.CreateCompatibleBitmap(source_dc, window_width, window_height)
            memory_dc.SelectObject(bitmap)
            result = ctypes.windll.user32.PrintWindow(hwnd, memory_dc.GetSafeHdc(), 2)
            info = bitmap.GetInfo()
            bits = bitmap.GetBitmapBits(True)
            image = Image.frombuffer(
                "RGB", (info["bmWidth"], info["bmHeight"]), bits, "raw", "BGRX", 0, 1
            ).copy()
            if not result:
                raise RuntimeError("PrintWindow failed; the MuMu window may be minimized.")
            return image.crop(
                (offset_x, offset_y, offset_x + client_width, offset_y + client_height)
            )
        finally:
            win32gui.DeleteObject(bitmap.GetHandle())
            memory_dc.DeleteDC()
            source_dc.DeleteDC()
            win32gui.ReleaseDC(hwnd, window_dc)

    def swipe(self, direction: str, settings: dict[str, float | int]) -> None:
        raise NotImplementedError("Window capture is a screenshot-only provider; select an ADB/scrcpy/MaaTouch control provider.")

    def close(self) -> None:
        self._hwnd = None
