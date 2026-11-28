from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image
from torchvision import transforms

from parkour_ai.dataset import ACTIONS
from parkour_ai.model import ParkourDataset, classification_metrics, compute_class_weights, create_model
from parkour_ai.dataset import Sample
from parkour_ai.preprocess import letterbox


def test_model_outputs_one_logit_per_action_without_pretrained_download() -> None:
    network = create_model(pretrained=False)
    network.eval()
    with torch.inference_mode():
        image = letterbox(Image.new("RGB", (160, 90)), 64)
        output = network(transforms.ToTensor()(image).unsqueeze(0))
    assert tuple(output.shape) == (1, len(ACTIONS))
    assert all(parameter.device.type == "cpu" for parameter in network.parameters())


def test_training_horizontal_flip_remaps_left_and_right_only(tmp_path, monkeypatch) -> None:
    from parkour_ai import model

    image_path = tmp_path / "lane.png"
    Image.new("RGB", (80, 40), (100, 30, 20)).save(image_path)
    samples = [
        Sample(image_path, action, action, "session", 1)
        for action in ACTIONS
    ]
    monkeypatch.setattr(model.random, "random", lambda: 0.0)
    dataset = ParkourDataset(samples, 64, training=True, horizontal_flip_probability=0.25, color_jitter_strength=0.0)
    labels = [dataset[index][1] for index in range(len(dataset))]
    indices = {action: index for index, action in enumerate(ACTIONS)}
    assert labels[indices["left"]] == indices["right"]
    assert labels[indices["right"]] == indices["left"]
    for action in ("jump", "slide", "nothing"):
        assert labels[indices[action]] == indices[action]


def test_validation_transform_is_deterministic_and_never_augmented(tmp_path, monkeypatch) -> None:
    from parkour_ai import model

    image_path = tmp_path / "scene.png"
    Image.new("RGB", (80, 40), (100, 30, 20)).save(image_path)
    sample = Sample(image_path, "left", "a", "session", 1)
    dataset = ParkourDataset(
        [sample], 64, training=False, horizontal_flip_probability=0.25, color_jitter_strength=0.2
    )
    monkeypatch.setattr(model.random, "random", lambda: 0.0)
    first, first_label = dataset[0]
    second, second_label = dataset[0]
    assert dataset.horizontal_flip_probability == 0
    assert dataset.color_jitter is None
    assert first_label == second_label
    assert torch.equal(first, second)


def test_resnet18_backbone_outputs_action_logits() -> None:
    network = create_model(pretrained=False, trainable_blocks=1)
    network.eval()
    with torch.inference_mode():
        output = network(torch.zeros((1, 3, 64, 64)))
    assert tuple(output.shape) == (1, len(ACTIONS))


def test_classification_metrics_report_macro_scores() -> None:
    import numpy as np

    confusion = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)
    confusion[0, 0] = 2  # left correct
    confusion[0, 4] = 2  # left -> nothing
    confusion[4, 4] = 6  # nothing correct
    metrics = classification_metrics(confusion)
    assert metrics["accuracy"] == 0.8
    assert metrics["per_class"]["left"]["recall"] == 0.5
    assert metrics["per_class"]["nothing"]["precision"] == 0.75
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_augmentation_settings_are_bounded(tmp_path) -> None:
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (16, 16)).save(image_path)
    sample = Sample(image_path, "nothing", "auto", "session", 1)
    with pytest.raises(ValueError, match="between 0 and 0.25"):
        ParkourDataset([sample], 64, training=True, horizontal_flip_probability=0.5)
    with pytest.raises(ValueError, match="between 0 and 0.25"):
        ParkourDataset([sample], 64, training=True, color_jitter_strength=0.9)


def test_inverse_sqrt_class_weights_reduce_idle_dominance() -> None:
    from collections import Counter

    counts = Counter({"left": 20, "right": 20, "jump": 14, "slide": 16, "nothing": 395})
    weights = compute_class_weights(counts, power=0.5)
    assert weights.shape == (len(ACTIONS),)
    assert abs(float(weights.mean()) - 1.0) < 1e-6
    assert weights[ACTIONS.index("nothing")] < weights[ACTIONS.index("left")]


def test_class_weight_power_zero_is_unweighted() -> None:
    from collections import Counter

    weights = compute_class_weights(Counter({action: index + 1 for index, action in enumerate(ACTIONS)}), 0.0)
    assert torch.allclose(weights, torch.ones_like(weights))


def _install_resume_test_doubles(monkeypatch, tmp_path):
    """Avoid real images/training while exercising best-checkpoint selection."""
    import numpy as np
    from parkour_ai import model

    samples = [
        Sample(tmp_path / f"{action}.png", action, "k", f"session-{index % 2}", index)
        for index, action in enumerate(ACTIONS * 2)
    ]
    monkeypatch.setattr(model, "load_samples", lambda _root, **_kwargs: (samples, []))
    monkeypatch.setattr(
        model, "split_by_session", lambda _samples, _fraction, _seed: (samples[:5], samples[5:])
    )
    monkeypatch.setattr(model, "create_model", lambda **_kwargs: torch.nn.Linear(1, 1))
    return model, np


def _write_resume_checkpoint(
    path, previous_macro_f1: float, validation_sessions: list[str] | None = None
) -> None:
    network = torch.nn.Linear(1, 1)
    payload = {
        "actions": list(ACTIONS),
        "backbone": "resnet18",
        "image_size": 64,
        "crop_contract": "{}",
        "state_dict": network.state_dict(),
        "best_validation_macro_f1": previous_macro_f1,
        "best_validation_accuracy": previous_macro_f1,
        "validation_metrics": {"accuracy": previous_macro_f1, "macro_f1": previous_macro_f1},
        "validation_confusion_matrix": [[0] * len(ACTIONS) for _ in ACTIONS],
    }
    if validation_sessions is not None:
        payload["validation_sessions"] = validation_sessions
    torch.save(payload, path)


def test_resume_keeps_existing_best_when_new_epochs_are_worse(tmp_path, monkeypatch) -> None:
    import numpy as np

    model, np = _install_resume_test_doubles(monkeypatch, tmp_path)
    checkpoint_path = tmp_path / "best.pt"
    _write_resume_checkpoint(checkpoint_path, 0.99)
    before = checkpoint_path.read_bytes()
    monkeypatch.setattr(
        model,
        "_run_epoch",
        lambda *_args: (0.0, 0.0, np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)),
    )

    summary = model.train_model(
        tmp_path,
        checkpoint_path,
        image_size=64,
        batch_size=2,
        epochs=1,
        pretrained=False,
        device_name="cpu",
        init_checkpoint=checkpoint_path,
        resume_existing=True,
    )
    assert summary["improved"] is False
    assert summary["previous_best_validation_macro_f1"] == 0.99
    assert summary["last_train_sample_count"] == 5
    assert checkpoint_path.read_bytes() == before


def test_resume_rescoring_when_validation_session_changes(tmp_path, monkeypatch) -> None:
    import numpy as np

    model, np = _install_resume_test_doubles(monkeypatch, tmp_path)
    checkpoint_path = tmp_path / "best.pt"
    _write_resume_checkpoint(checkpoint_path, 0.99, validation_sessions=["old-session"])
    monkeypatch.setattr(
        model,
        "_run_epoch",
        lambda *_args: (0.0, 0.0, np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)),
    )

    summary = model.train_model(
        tmp_path,
        checkpoint_path,
        image_size=64,
        batch_size=2,
        epochs=1,
        pretrained=False,
        device_name="cpu",
        init_checkpoint=checkpoint_path,
        resume_existing=True,
    )
    assert summary["improved"] is True
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert saved["improved"] is True
    assert saved["previous_best_validation_macro_f1"] == -1.0


def test_resume_replaces_existing_best_only_after_improvement(tmp_path, monkeypatch) -> None:
    import numpy as np

    model, np = _install_resume_test_doubles(monkeypatch, tmp_path)
    checkpoint_path = tmp_path / "best.pt"
    _write_resume_checkpoint(checkpoint_path, 0.0)
    monkeypatch.setattr(
        model,
        "_run_epoch",
        lambda *_args: (0.0, 1.0, np.eye(len(ACTIONS), dtype=np.int64)),
    )

    summary = model.train_model(
        tmp_path,
        checkpoint_path,
        image_size=64,
        batch_size=2,
        epochs=1,
        pretrained=False,
        device_name="cpu",
        init_checkpoint=checkpoint_path,
        resume_existing=True,
    )
    assert summary["improved"] is True
    assert summary["best_validation_macro_f1"] == 1.0
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert saved["improved"] is True
    assert saved["previous_best_validation_macro_f1"] == 0.0


def test_coin_reader_debounces_and_rejects_jumps(monkeypatch) -> None:
    from parkour_ai import coin_ocr
    from parkour_ai.coin_ocr import CoinReader

    class Engine:
        def __init__(self):
            self.values = [("140", 0.99), ("900", 0.99), ("142", 0.60), ("142", 0.60)]

        def ocr(self, *_args, **_kwargs):
            return [[self.values.pop(0)]]

    engine = Engine()
    monkeypatch.setattr(coin_ocr, "_engine", lambda: engine)
    reader = CoinReader([0, 0, 1, 1], max_monotonic_jump=500)
    image = Image.new("RGB", (100, 100))
    assert reader.read(image) == 140
    assert reader.read(image) == 140  # rejected jump
    assert reader.read(image) == 140  # first 142 is below confirm score
    assert reader.read(image) == 142  # debounce confirms it
