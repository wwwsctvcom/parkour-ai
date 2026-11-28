"""Windows foreground-window helpers: focus checks and automatic MuMu activation."""

from __future__ import annotations

import ctypes
import sys
import time


def foreground_window_title() -> str:
    """Return the title of the current foreground window."""
    if sys.platform != "win32":
        raise RuntimeError("Foreground-window gating is supported only on Windows.")

    try:
        import win32gui
    except ImportError as exc:
        raise RuntimeError("Install the Windows dependency with: pip install pywin32") from exc

    handle = win32gui.GetForegroundWindow()
    return win32gui.GetWindowText(handle).strip()


def is_target_window_focused(title_fragment: str) -> bool:
    """Check whether a non-empty configured title fragment matches the foreground window."""
    if not title_fragment.strip():
        return False
    return title_fragment.casefold() in foreground_window_title().casefold()


def find_target_window(title_fragment: str) -> int | None:
    """Find the best visible top-level window for a title fragment.

    MuMu exposes both a manager window and one ``MuMu安卓设备-*`` game window.
    Windows containing the ``nemuwin`` render child are preferred so automatic
    focus lands on the game surface rather than the multi-instance manager.
    """
    if sys.platform != "win32":
        return None
    needle = title_fragment.strip().casefold()
    if not needle:
        return None
    try:
        import win32gui
    except ImportError as exc:
        raise RuntimeError("Install the Windows dependency with: pip install pywin32") from exc

    candidates: list[tuple[bool, bool, int, int, str]] = []

    def has_render_child(hwnd: int) -> bool:
        found = False

        def visit(child: int, _param) -> bool:
            nonlocal found
            try:
                if win32gui.GetClassName(child).casefold() == "nemuwin":
                    found = True
            except Exception:
                return True
            return True

        try:
            win32gui.EnumChildWindows(hwnd, visit, None)
        except Exception:
            return False
        return found

    def visit(hwnd: int, _param) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        try:
            title = win32gui.GetWindowText(hwnd)
        except Exception:
            return True
        if needle not in title.casefold():
            return True
        _left, _top, width, height = win32gui.GetClientRect(hwnd)
        if width < 160 or height < 160:
            return True
        candidates.append(
            (has_render_child(hwnd), title.strip().casefold() == needle, width * height, hwnd, title)
        )
        return True

    win32gui.EnumWindows(visit, None)
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return candidates[0][3]


def focus_window(title_fragment: str) -> bool:
    """Bring the matching MuMu game window to the foreground.

    Returns ``True`` only when the window is actually the foreground window
    after activation. The AttachThreadInput fallback works around Windows'
    foreground-lock rules when this is called from a background UI process.
    """
    if sys.platform != "win32":
        return False
    try:
        import win32con
        import win32gui
    except ImportError as exc:
        raise RuntimeError("Install the Windows dependency with: pip install pywin32") from exc

    hwnd = find_target_window(title_fragment)
    if hwnd is None:
        return False

    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
        win32gui.BringWindowToTop(hwnd)
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        pass

    if win32gui.GetForegroundWindow() != hwnd:
        try:
            import win32process
        except ImportError:
            win32process = None
        user32 = ctypes.windll.user32
        foreground = win32gui.GetForegroundWindow()
        foreground_thread = 0
        if foreground and win32process is not None:
            foreground_thread, _pid = win32process.GetWindowThreadProcessId(foreground)
        current_thread = ctypes.windll.kernel32.GetCurrentThreadId()
        attached = False
        try:
            if foreground_thread and foreground_thread != current_thread:
                attached = bool(user32.AttachThreadInput(current_thread, foreground_thread, True))
            win32gui.BringWindowToTop(hwnd)
            win32gui.SetForegroundWindow(hwnd)
            try:
                win32gui.SetFocus(hwnd)
            except Exception:
                pass
        except Exception:
            pass
        finally:
            if attached:
                try:
                    user32.AttachThreadInput(current_thread, foreground_thread, False)
                except Exception:
                    pass

    time.sleep(0.08)
    return win32gui.GetForegroundWindow() == hwnd
