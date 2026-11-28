from __future__ import annotations

import os
from pathlib import Path

import pytest

if os.environ.get("RUN_OPENVINO_TESTS") != "1":
    pytest.skip(
        "OpenVINO keeps non-daemon threads alive; set RUN_OPENVINO_TESTS=1 to run",
        allow_module_level=True,
    )

torch = pytest.importorskip("torch")
ov = pytest.importorskip("openvino")

from PIL import Image
from torchvision import transforms

from parkour_ai.dataset import ACTIONS
from parkour_ai.ov_backend import OpenVINOBackend, ir_path_for
from parkour_ai.preprocess import letterbox, model_input_array


def _tiny_ir(tmp_path: Path) -> Path:
    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = torch.nn.Sequential(
                torch.nn.Conv2d(3, 8, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d(1),
                torch.nn.Flatten(),
            )
            self.head = torch.nn.Linear(8, len(ACTIONS))

        def forward(self, x):
            return self.head(self.features(x))

    model = Tiny().eval()
    converted = ov.convert_model(model, example_input=torch.zeros(1, 3, 224, 224))
    converted.reshape({0: [1, 3, 224, 224]})
    xml = tmp_path / "tiny.xml"
    ov.save_model(converted, xml, compress_to_fp16=False)
    return xml


def _metadata_checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "best.pt"
    torch.save(
        {
            "actions": list(ACTIONS),
            "image_size": 224,
            "architecture": "single_frame",
            "state_dict": {},
        },
        path,
    )
    return path


def test_numpy_preprocess_matches_torchvision() -> None:
    image = Image.new("RGB", (380, 676), (20, 40, 60))
    torch_tensor = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )(letterbox(image, 224))
    numpy_array = model_input_array(image, 224)[0]
    diff = abs(torch_tensor.numpy() - numpy_array).max()
    assert diff < 1e-5


def test_ir_path_validation(tmp_path: Path) -> None:
    assert ir_path_for(tmp_path, "int8").name == "best_int8.xml"
    with pytest.raises(ValueError, match="precision"):
        ir_path_for(tmp_path, "fp16")


def test_openvino_backend_predicts_with_metadata(tmp_path: Path) -> None:
    checkpoint = _metadata_checkpoint(tmp_path)
    xml = _tiny_ir(tmp_path)
    backend = OpenVINOBackend(checkpoint, xml, device="CPU", threads=1)
    action, confidence = backend.predict(Image.new("RGB", (380, 676), (1, 2, 3)))
    assert action in ACTIONS
    assert 0.0 <= confidence <= 1.0


def test_openvino_backend_requires_ir(tmp_path: Path) -> None:
    checkpoint = _metadata_checkpoint(tmp_path)
    with pytest.raises(FileNotFoundError, match="IR not found"):
        OpenVINOBackend(checkpoint, tmp_path / "missing.xml")
