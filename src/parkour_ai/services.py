"""Tk-independent business services for the desktop control panel."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from parkour_ai.cli import load_config
from parkour_ai.review import SessionInfo, list_sessions

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ProcessStatus:
    name: str
    process: subprocess.Popen | None = None
    started_at: float | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=600))
    reader: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None


class ProjectService:
    """Owns data/model status and long-running collection/training/inference processes."""

    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = ROOT / self.config_path
        self.config = load_config(self.config_path)
        paths = self.config.get("paths", {}) if isinstance(self.config.get("paths"), dict) else {}
        data_root = Path(str(paths.get("data", "data")))
        self.data_root = data_root if data_root.is_absolute() else ROOT / data_root
        self.training = self.config.get("training", {}) if isinstance(self.config.get("training"), dict) else {}
        game = self.config.get("game", {}) if isinstance(self.config.get("game"), dict) else {}
        self.target_window_title = str(game.get("target_window_title", "MuMu"))
        self.auto_focus = bool(game.get("auto_focus", True))
        play = self.config.get("play", {}) if isinstance(self.config.get("play"), dict) else {}
        self.play_backend = str(play.get("backend", "torch")).casefold()
        ov_settings = play.get("openvino", {}) if isinstance(play.get("openvino"), dict) else {}
        self.ov_precision = str(ov_settings.get("precision", "int8")).casefold()
        ov_dir = Path(str(ov_settings.get("dir", "artifacts/openvino")))
        self.ov_dir = ov_dir if ov_dir.is_absolute() else ROOT / ov_dir
        output = Path(str(self.training.get("output", "artifacts/best.pt")))
        self.best_model_path = output if output.is_absolute() else ROOT / output
        self._processes: dict[str, ProcessStatus] = {}
        self._lock = threading.Lock()
        self._best_cache_key: tuple[int, int] | None = None
        self._best_cache: dict[str, Any] = {}

    # ---------- read-only status ----------

    def sessions(self) -> list[SessionInfo]:
        return list_sessions(self.data_root)

    def status(self) -> dict[str, Any]:
        sessions = self.sessions()
        action_counts: dict[str, int] = {}
        source_counts: dict[str, int] = {}
        for info in sessions:
            for action, count in info.actions.items():
                action_counts[action] = action_counts.get(action, 0) + count
            for source, count in info.capture_sources.items():
                source_counts[source] = source_counts.get(source, 0) + count
        best: dict[str, Any] = {
            "path": str(self.best_model_path),
            "exists": self.best_model_path.is_file(),
            "size_mb": round(self.best_model_path.stat().st_size / (1024 * 1024), 1)
            if self.best_model_path.is_file()
            else None,
        }
        if best["exists"]:
            try:
                stat = self.best_model_path.stat()
                cache_key = (int(stat.st_mtime_ns), int(stat.st_size))
                if self._best_cache_key != cache_key:
                    import torch

                    checkpoint = torch.load(self.best_model_path, map_location="cpu", weights_only=True)
                    self._best_cache = {
                        "accuracy": checkpoint.get("best_validation_accuracy"),
                        "macro_f1": checkpoint.get("best_validation_macro_f1"),
                        "balanced_accuracy": (checkpoint.get("validation_metrics") or {}).get("balanced_accuracy"),
                        "backbone": checkpoint.get("backbone"),
                        "image_size": checkpoint.get("image_size"),
                        "observation_sources": checkpoint.get("observation_sources") or [],
                        "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)),
                    }
                    self._best_cache_key = cache_key
                best.update(self._best_cache)
            except Exception as exc:
                best["error"] = str(exc)
        return {
            "sessions": len(sessions),
            "samples": sum(info.total for info in sessions),
            "actions": action_counts,
            "sources": source_counts,
            "best_model": best,
            "running": self.running(),
            "auto_focus": self.auto_focus,
            "target_window": self.target_window_title,
            "play_backend": self.play_backend,
            "ov_precision": self.ov_precision,
            "openvino": self.openvino_status(),
        }

    def request_undo_last_sample(self) -> bool:
        """Ask the running collector subprocess to delete its latest sample card."""
        state = self._processes.get("collect")
        if state is None or not state.running:
            return False
        request = self.data_root / ".collector_undo_request"
        request.parent.mkdir(parents=True, exist_ok=True)
        request.write_text(str(time.time()), encoding="utf-8")
        return True

    def logs(self, name: str) -> list[str]:
        state = self._processes.get(name)
        return list(state.logs) if state else []

    def running(self) -> dict[str, bool]:
        """Cheap process-state snapshot that does not rescan the dataset."""
        return {name: state.running for name, state in self._processes.items()}

    def settings(self) -> dict[str, Any]:
        """Editable settings exposed by the UI settings page."""
        device = self.config.get("device", {}) if isinstance(self.config.get("device"), dict) else {}
        collector = self.config.get("collector", {}) if isinstance(self.config.get("collector"), dict) else {}
        play = self.config.get("play", {}) if isinstance(self.config.get("play"), dict) else {}
        training = self.config.get("training", {}) if isinstance(self.config.get("training"), dict) else {}
        adb = self.config.get("adb", {}) if isinstance(self.config.get("adb"), dict) else {}
        return {
            "screenshot": str(device.get("screenshot", "window")),
            "control": str(device.get("control", "keyboard")),
            "adb_serial": str(adb.get("serial") or ""),
            "backend": str(play.get("backend", "torch")),
            "ov_precision": self.ov_precision,
            "confidence_threshold": float(play.get("confidence_threshold", 0.5)),
            "play_interval_ms": int(play.get("interval_ms", 40)),
            "collector_interval_ms": int(collector.get("interval_ms", 40)),
            "training_epochs": int(training.get("epochs", 12)),
        }

    def update_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist UI-editable settings into config.yaml."""
        merged = dict(self.settings())
        merged.update({key: value for key, value in values.items() if key in merged})
        if merged["screenshot"] not in {"window", "scrcpy"}:
            raise ValueError("screenshot must be window or scrcpy")
        if merged["control"] not in {"keyboard", "maatouch"}:
            raise ValueError("control must be keyboard or maatouch")
        if merged["backend"] not in {"torch", "openvino"}:
            raise ValueError("backend must be torch or openvino")
        if merged["ov_precision"] not in {"fp32", "int8"}:
            raise ValueError("OpenVINO precision must be fp32 or int8")
        if not 0.0 <= float(merged["confidence_threshold"]) <= 1.0:
            raise ValueError("confidence threshold must be between 0 and 1")
        if int(merged["play_interval_ms"]) < 30 or int(merged["collector_interval_ms"]) < 30:
            raise ValueError("intervals must be at least 30 ms")
        if int(merged["training_epochs"]) < 1:
            raise ValueError("training epochs must be at least 1")

        config = self.config
        config.setdefault("device", {})["screenshot"] = merged["screenshot"]
        config["device"]["control"] = merged["control"]
        config.setdefault("adb", {})["serial"] = merged["adb_serial"] or None
        config.setdefault("play", {})["backend"] = merged["backend"]
        config["play"].setdefault("openvino", {})["precision"] = merged["ov_precision"]
        config["play"]["confidence_threshold"] = float(merged["confidence_threshold"])
        config["play"]["interval_ms"] = int(merged["play_interval_ms"])
        config.setdefault("collector", {})["interval_ms"] = int(merged["collector_interval_ms"])
        config.setdefault("training", {})["epochs"] = int(merged["training_epochs"])
        self.config_path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        self.play_backend = merged["backend"]
        self.ov_precision = merged["ov_precision"]
        return self.settings()

    def openvino_status(self) -> dict[str, Any]:
        """Report IR availability and deployment metadata for the UI."""
        files: dict[str, Any] = {}
        for precision in ("fp32", "int8"):
            xml = self.ov_dir / f"best_{precision}.xml"
            binary = self.ov_dir / f"best_{precision}.bin"
            files[precision] = {
                "exists": xml.is_file() and binary.is_file(),
                "xml": str(xml),
                "bin": str(binary),
                "size_mb": round((xml.stat().st_size + binary.stat().st_size) / (1024 * 1024), 1)
                if xml.is_file() and binary.is_file()
                else None,
            }
        deployment = None
        metadata_path = self.ov_dir / "deployment.json"
        if metadata_path.is_file():
            try:
                deployment = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                deployment = None
        return {
            "dir": str(self.ov_dir),
            "precision": self.ov_precision,
            "files": files,
            "deployment": deployment,
            "export_running": self._processes.get("export_openvino").running
            if "export_openvino" in self._processes
            else False,
        }

    def focus_game(self) -> bool:
        """Bring the configured MuMu window to the foreground."""
        from parkour_ai.window import focus_window

        return focus_window(self.target_window_title)

    def open_data_folder(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self._open_folder(self.data_root)

    def open_artifacts_folder(self) -> None:
        self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
        self._open_folder(self.best_model_path.parent)

    def open_openvino_folder(self) -> None:
        self.ov_dir.mkdir(parents=True, exist_ok=True)
        self._open_folder(self.ov_dir)

    @staticmethod
    def _open_folder(path: Path) -> None:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            raise RuntimeError("Opening folders is supported only on Windows.")

    # ---------- process control ----------

    def _command(
        self,
        name: str,
        execute: bool = False,
        *,
        backend: str | None = None,
        precision: str | None = None,
    ) -> list[str]:
        python = sys.executable
        base = [python, "-u", "-m", "parkour_ai", "--config", str(self.config_path), name]
        if name == "collect":
            return base
        if name == "train":
            return base
        if name == "train_rl":
            return [python, "-u", str(ROOT / "scripts" / "train_ppo.py"), "--config", str(self.config_path)]
        if name == "export_openvino":
            return [
                python,
                "-u",
                "-m",
                "parkour_ai",
                "--config",
                str(self.config_path),
                "export-openvino",
                "--precision",
                precision or "both",
            ]
        if name == "play":
            chosen_backend = str(backend or self.play_backend).casefold()
            if chosen_backend not in {"torch", "openvino"}:
                raise ValueError(f"Unsupported inference backend: {chosen_backend!r}")
            args = [*base, "--model", str(self.best_model_path), "--backend", chosen_backend]
            if chosen_backend == "openvino":
                args.extend(["--precision", str(precision or self.ov_precision).casefold()])
            else:
                args.extend(["--device", "cuda"])
            if execute:
                args.append("--execute")
            return args
        raise ValueError(f"Unsupported process: {name}")

    def start(
        self,
        name: str,
        *,
        execute: bool = False,
        backend: str | None = None,
        precision: str | None = None,
    ) -> ProcessStatus:
        if name not in {"collect", "train", "train_rl", "play", "export_openvino"}:
            raise ValueError(f"Unsupported process: {name}")
        with self._lock:
            state = self._processes.setdefault(name, ProcessStatus(name))
            if state.running:
                return state
            if name in {"play", "export_openvino"} and not self.best_model_path.is_file():
                raise FileNotFoundError(f"Best model not found: {self.best_model_path}")
            if name == "play" and str(backend or self.play_backend).casefold() == "openvino":
                chosen_precision = str(precision or self.ov_precision).casefold()
                xml = self.ov_dir / f"best_{chosen_precision}.xml"
                if not xml.is_file():
                    raise FileNotFoundError(
                        f"OpenVINO {chosen_precision.upper()} IR not found: {xml}. "
                        "Use 'Export IR' in the Deploy page first."
                    )
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            process = subprocess.Popen(
                self._command(name, execute=execute, backend=backend, precision=precision),
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
            state.process = process
            state.started_at = time.time()
            state.logs.clear()
            state.reader = threading.Thread(
                target=self._read_logs,
                args=(state,),
                name=f"parkour-{name}-logs",
                daemon=True,
            )
            state.reader.start()
            return state

    def _read_logs(self, state: ProcessStatus) -> None:
        assert state.process is not None
        stream = state.process.stdout
        if stream is None:
            return
        for line in iter(stream.readline, ""):
            state.logs.append(line.rstrip())
        stream.close()

    def stop(self, name: str) -> None:
        state = self._processes.get(name)
        if state is None or state.process is None:
            return
        process = state.process
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        state.process = None

    def shutdown(self) -> None:
        for name in list(self._processes):
            self.stop(name)

    def stop_all(self) -> None:
        self.shutdown()
