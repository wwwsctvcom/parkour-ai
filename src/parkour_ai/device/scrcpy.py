"""Optional scrcpy screenshot/touch provider."""

from __future__ import annotations

import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from parkour_ai.device.adb import AdbDevice


class ScrcpyDevice:
    def __init__(self, adb: AdbDevice, settings: dict[str, Any]) -> None:
        self.adb = adb
        self.settings = settings
        self.server_jar = Path(settings.get("server_jar", "vendor/runtime/scrcpy/scrcpy-server-v5.0.1.jar"))
        self.remote_jar = settings.get("remote_jar", "/data/local/tmp/scrcpy-server.jar")
        self.server_version = str(settings.get("server_version", "5.0.1"))
        self.max_size = int(settings.get("max_size", 1280))
        self.max_fps = int(settings.get("max_fps", 10))
        self.bitrate = int(settings.get("bitrate", 4_000_000))
        self.custom_codec_options = bool(settings.get("custom_codec_options", True))
        self.enable_control = bool(settings.get("control", True))
        self._video: socket.socket | None = None
        self._control: socket.socket | None = None
        self._shell = None
        self._alive = False
        self._frame: np.ndarray | None = None
        self._frame_ns = 0
        self._resolution = (0, 0)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._decode_error: BaseException | None = None

    @property
    def serial(self) -> str:
        return self.adb._ensure_connected()

    def connect(self) -> None:
        if self._alive:
            return
        if not self.server_jar.is_file():
            raise FileNotFoundError(f"scrcpy server JAR not found: {self.server_jar}")
        self.adb._device_run("push", str(self.server_jar), self.remote_jar)
        codec_options = (
            "key_profile=1,key_level=4096,key_capture_rate=" + str(self.max_fps)
            if self.custom_codec_options
            else ""
        )
        control_value = "true" if self.enable_control else "false"
        if self.server_version == "1.20":
            command = [
                f"CLASSPATH={self.remote_jar}", "app_process", "/", "com.genymobile.scrcpy.Server", "1.20",
                "info", str(self.max_size), str(self.bitrate), str(self.max_fps), "-1", "true", "-", "false",
                control_value, "0", "false", "false", codec_options or "-", "-", "false",
            ]
        elif self.server_version == "1.25":
            command = [
                f"CLASSPATH={self.remote_jar}", "app_process", "/", "com.genymobile.scrcpy.Server", "1.25",
                "log_level=info", f"max_size={self.max_size}", f"bit_rate={self.bitrate}",
                f"max_fps={self.max_fps}", "lock_video_orientation=-1", "tunnel_forward=true",
                f"control={control_value}", "display_id=0", "show_touches=false", "stay_awake=false",
                "power_off_on_close=false", "clipboard_autosync=false", "downsize_on_error=false",
            ]
            if codec_options:
                command.append(f"codec_options={codec_options}")
        elif self.server_version.startswith("5."):
            # scrcpy 5.x key=value protocol. Disable all optional metadata except
            # stream meta so we can read the actual encoded width/height.
            command = [
                f"CLASSPATH={self.remote_jar}", "app_process", "/", "com.genymobile.scrcpy.Server",
                self.server_version,
                "log_level=info",
                "video=true",
                "audio=false",
                f"control={control_value}",
                "tunnel_forward=true",
                f"max_size={self.max_size}",
                f"max_fps={self.max_fps}",
                f"video_bit_rate={self.bitrate}",
                "video_codec=h264",
                "send_device_meta=false",
                "send_stream_meta=true",
                "send_frame_meta=false",
                "send_dummy_byte=true",
                "stay_awake=false",
                "power_off_on_close=false",
            ]
        else:
            raise ValueError(f"Unsupported scrcpy server_version: {self.server_version!r}")
        # Execute server through adbutils' streaming shell API supplied by the scrcpy provider.
        from adbutils import adb

        device = adb.device(serial=self.serial)
        self._shell = device.shell(command, stream=True)
        self._shell.conn.settimeout(5)
        initial = self._shell.read(10)
        if b"Aborted" in initial or b"ERROR" in initial:
            raise RuntimeError(f"scrcpy server failed to start: {initial!r}")
        self._video = self._connect_socket(device)
        if self._video.recv(1) != b"\x00":
            raise RuntimeError("scrcpy video socket missing dummy byte")
        self._control = self._connect_socket(device) if self.enable_control else None
        if self.server_version.startswith("5."):
            # send_device_meta=false, send_stream_meta=true:
            # codec id (4 bytes) + session meta (flags, width, height).
            codec_id = self._recv_exact(self._video, 4)
            meta = self._recv_exact(self._video, 12)
            _flags, width, height = struct.unpack(">iii", meta)
            if width <= 0 or height <= 0:
                width, height = self.adb.screen_size()
            self._resolution = (int(width), int(height))
        else:
            device_name = self._video.recv(64).decode("utf-8", errors="replace").rstrip("\x00")
            if not device_name:
                raise RuntimeError("scrcpy server did not report its device name")
            resolution = self._video.recv(4)
            self._resolution = struct.unpack(">HH", resolution)
        self._video.setblocking(False)
        self._alive = True
        self._thread = threading.Thread(target=self._decode, name="scrcpy-h264", daemon=True)
        self._thread.start()

    @staticmethod
    def _recv_exact(sock: socket.socket, size: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < size:
            chunk = sock.recv(size - len(chunks))
            if not chunk:
                raise ConnectionError("scrcpy socket closed during handshake")
            chunks.extend(chunk)
        return bytes(chunks)

    @staticmethod
    def _connect_socket(device):
        from adbutils import Network

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                sock = device.create_connection(Network.LOCAL_ABSTRACT, "scrcpy")
                sock.settimeout(5)
                return sock
            except Exception:
                time.sleep(0.1)
        raise TimeoutError("Could not connect to scrcpy abstract socket")

    def _decode(self) -> None:
        try:
            from av.codec import CodecContext
            from av.error import InvalidDataError
        except ImportError as exc:
            self._alive = False
            raise RuntimeError("Install the optional dependency `av` to use scrcpy capture.") from exc
        codec = CodecContext.create("h264", "r")
        while self._alive and self._video:
            try:
                packet_data = self._video.recv(65536)
                if not packet_data:
                    raise ConnectionError("scrcpy video stream ended")
                for packet in codec.parse(packet_data):
                    for frame in codec.decode(packet):
                        rgb = frame.to_ndarray(format="rgb24")
                        with self._lock:
                            self._frame = rgb
                            self._frame_ns = time.monotonic_ns()
                            self._resolution = (rgb.shape[1], rgb.shape[0])
            except (BlockingIOError, InvalidDataError):
                time.sleep(0.001)
            except OSError:
                if self._alive:
                    self._alive = False
                    return
            except BaseException as exc:
                self._decode_error = exc
                self._alive = False
                return

    def screenshot(self) -> Image.Image:
        self.connect()
        cutoff = time.monotonic() + 2
        after = time.monotonic_ns()
        while time.monotonic() < cutoff:
            with self._lock:
                if self._frame is not None and self._frame_ns >= after:
                    return Image.fromarray(self._frame.copy(), mode="RGB")
            if self._decode_error is not None:
                raise RuntimeError(f"scrcpy decoder failed: {self._decode_error!r}") from self._decode_error
            if not self._alive and self._thread is not None and not self._thread.is_alive():
                raise RuntimeError("scrcpy decoder stopped before delivering a frame")
            time.sleep(0.005)
        # scrcpy only emits frames when the screen changes; reuse the last known frame.
        with self._lock:
            if self._frame is not None:
                return Image.fromarray(self._frame.copy(), mode="RGB")
        raise TimeoutError("No scrcpy frame received")

    def screen_size(self) -> tuple[int, int]:
        self.connect()
        return self._resolution

    def swipe(self, direction: str, settings: dict[str, float | int]) -> None:
        self.connect()
        width, height = self._resolution
        if direction not in {"left", "right", "jump", "slide"}:
            raise ValueError(f"Unsupported action {direction!r}")
        x_center = float(settings.get("swipe_x", 0.5))
        y_start = float(settings.get("vertical_start_y", 0.78))
        y_end = float(settings.get("vertical_end_y", 0.32))
        x_start = float(settings.get("horizontal_start_x", 0.68))
        x_end = float(settings.get("horizontal_end_x", 0.32))
        if direction == "left":
            start, end = (x_start, y_start), (x_end, y_start)
        elif direction == "right":
            start, end = (x_end, y_start), (x_start, y_start)
        elif direction == "jump":
            start, end = (x_center, y_start), (x_center, y_end)
        else:
            start, end = (x_center, y_end), (x_center, y_start)
        delay_s = max(0.08, int(settings.get("swipe_duration_ms", 170)) / 1000)
        sx, sy = round(start[0] * width), round(start[1] * height)
        ex, ey = round(end[0] * width), round(end[1] * height)
        with self._lock:
            self._send_touch(0, sx, sy)
            time.sleep(delay_s / 2)
            self._send_touch(2, ex, ey)
            time.sleep(delay_s / 2)
            self._send_touch(1, ex, ey)

    def _send_touch(self, action: int, x: int, y: int) -> None:
        if self._control is None:
            raise RuntimeError("scrcpy control socket is not connected")
        width, height = self._resolution
        if self.server_version.startswith("5."):
            # scrcpy 5.x TYPE_INJECT_TOUCH_EVENT: includes actionButton and buttons.
            packet = struct.pack(">BBqiiHHHii", 2, action, 0, x, y, width, height, 0xFFFF, 0, 0)
        else:
            # scrcpy v1.20 TYPE_INJECT_TOUCH_EVENT packet.
            packet = struct.pack(">BBqiiHHHi", 2, action, -1, x, y, width, height, 0xFFFF, 1)
        self._control.sendall(packet)

    def close(self) -> None:
        self._alive = False
        if self._thread is not None:
            self._thread.join(timeout=1)
        for sock in (self._video, self._control):
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
        if self._shell is not None:
            try:
                self._shell.close()
            except Exception:
                pass
        self._video = self._control = self._shell = None

    def __del__(self) -> None:
        self.close()
