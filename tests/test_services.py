from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from parkour_ai.services import ProjectService


def _service(tmp_path: Path) -> ProjectService:
    config = {
        "paths": {"data": str(tmp_path / "data")},
        "training": {"output": str(tmp_path / "artifacts" / "best.pt")},
        "play": {
            "backend": "torch",
            "openvino": {"precision": "int8", "dir": str(tmp_path / "artifacts" / "openvino")},
        },
        "game": {"target_window_title": "MuMu"},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return ProjectService(config_path)


def test_empty_project_status(tmp_path: Path) -> None:
    service = _service(tmp_path)
    status = service.status()
    assert status["sessions"] == 0
    assert status["samples"] == 0
    assert status["best_model"]["exists"] is False
    assert service.sessions() == []
    assert service.running() == {}
    assert status["auto_focus"] is True
    assert status["target_window"] == "MuMu"


def test_focus_game_uses_configured_window(monkeypatch, tmp_path: Path) -> None:
    service = _service(tmp_path)
    calls: list[str] = []

    def fake_focus(title: str) -> bool:
        calls.append(title)
        return True

    monkeypatch.setattr("parkour_ai.window.focus_window", fake_focus)
    assert service.focus_game() is True
    assert calls == ["MuMu"]


def test_play_requires_best_model(tmp_path: Path) -> None:
    service = _service(tmp_path)
    with pytest.raises(FileNotFoundError, match="Best model"):
        service.start("play")


def test_process_commands_use_best_model(tmp_path: Path) -> None:
    service = _service(tmp_path)
    assert service._command("collect")[-1] == "collect"
    assert service._command("train")[-1] == "train"
    play = service._command("play", execute=True)
    assert "--model" in play
    assert str(service.best_model_path) in play
    assert play[-1] == "--execute"
    assert play[play.index("--backend") + 1] == "torch"
    assert play[play.index("--device") + 1] == "cuda"


def test_openvino_play_command_uses_precision(tmp_path: Path) -> None:
    service = _service(tmp_path)
    command = service._command("play", backend="openvino", precision="int8")
    assert command[command.index("--backend") + 1] == "openvino"
    assert command[command.index("--precision") + 1] == "int8"
    assert "--device" not in command


def test_export_command_targets_openvino(tmp_path: Path) -> None:
    service = _service(tmp_path)
    command = service._command("export_openvino", precision="both")
    assert command[-2:] == ["--precision", "both"]


def test_openvino_play_requires_ir(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.best_model_path.parent.mkdir(parents=True)
    service.best_model_path.write_bytes(b"placeholder")
    with pytest.raises(FileNotFoundError, match="OpenVINO INT8 IR"):
        service.start("play", backend="openvino", precision="int8")


class _RunningProcess:
    def poll(self):
        return None


def test_undo_last_sample_requires_running_collector(tmp_path: Path) -> None:
    from parkour_ai.services import ProcessStatus

    service = _service(tmp_path)
    assert service.request_undo_last_sample() is False
    service._processes["collect"] = ProcessStatus("collect", process=_RunningProcess())
    assert service.request_undo_last_sample() is True
    assert (service.data_root / ".collector_undo_request").is_file()


def test_settings_round_trip(tmp_path: Path) -> None:
    service = _service(tmp_path)
    updated = service.update_settings(
        {
            "screenshot": "scrcpy",
            "control": "maatouch",
            "adb_serial": "127.0.0.1:16416",
            "backend": "openvino",
            "ov_precision": "fp32",
            "confidence_threshold": 0.6,
            "play_interval_ms": 40,
            "collector_interval_ms": 40,
            "training_epochs": 8,
        }
    )
    assert updated["screenshot"] == "scrcpy"
    assert updated["backend"] == "openvino"
    reloaded = ProjectService(service.config_path)
    assert reloaded.settings()["control"] == "maatouch"
    assert reloaded.settings()["ov_precision"] == "fp32"
    assert reloaded.settings()["training_epochs"] == 8


def test_rl_training_command_targets_script(tmp_path: Path) -> None:
    service = _service(tmp_path)
    command = service._command("train_rl")
    assert any("train_ppo.py" in part for part in command)
    assert "--config" in command
