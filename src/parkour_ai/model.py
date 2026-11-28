"""ResNet18 behavior-cloning model, training loop, and checkpoint helpers."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from parkour_ai.dataset import ACTIONS, Sample, load_samples, split_by_session
from parkour_ai.preprocess import letterbox


class ParkourDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        samples: list[Sample],
        image_size: int,
        training: bool,
        horizontal_flip_probability: float = 0.0,
        color_jitter_strength: float = 0.08,
    ) -> None:
        if not 0.0 <= horizontal_flip_probability <= 0.25:
            raise ValueError("horizontal_flip_probability must be between 0 and 0.25")
        if not 0.0 <= color_jitter_strength <= 0.25:
            raise ValueError("color_jitter_strength must be between 0 and 0.25")
        self.samples = samples
        self.action_to_index = {action: index for index, action in enumerate(ACTIONS)}
        self.image_size = image_size
        self.training = training
        self.horizontal_flip_probability = horizontal_flip_probability if training else 0.0
        self.color_jitter_strength = color_jitter_strength if training else 0.0
        self.color_jitter = (
            transforms.ColorJitter(
                brightness=color_jitter_strength,
                contrast=color_jitter_strength,
                saturation=color_jitter_strength,
                hue=min(0.02, color_jitter_strength / 4),
            )
            if training and color_jitter_strength > 0
            else None
        )
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample.image_path) as source:
            image = letterbox(source.convert("RGB"), self.image_size)
        action = sample.action
        if self.horizontal_flip_probability and random.random() < self.horizontal_flip_probability:
            image = ImageOps.mirror(image)
            action = {"left": "right", "right": "left"}.get(action, action)
        if self.color_jitter is not None:
            image = self.color_jitter(image)
        return self.transform(image), self.action_to_index[action]


def create_model(
    pretrained: bool = True,
    num_classes: int = len(ACTIONS),
    trainable_blocks: int = 2,
) -> nn.Module:
    """Build the ImageNet-pretrained ResNet18 transfer-learning classifier."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    network = models.resnet18(weights=weights)
    for parameter in network.parameters():
        parameter.requires_grad = False
    layers = [network.layer1, network.layer2, network.layer3, network.layer4]
    if trainable_blocks > 0:
        for layer in layers[-trainable_blocks:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
    for parameter in network.fc.parameters():
        parameter.requires_grad = True
    network.fc = nn.Linear(network.fc.in_features, num_classes)
    return network


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(counts: Counter[str], power: float, device: torch.device | str = "cpu") -> torch.Tensor:
    """Apply mild inverse-square-root class weighting without duplicating scarce samples."""
    if not 0.0 <= power <= 0.5:
        raise ValueError("class_balance_power must be between 0 and 0.5")
    missing = [action for action in ACTIONS if counts[action] <= 0]
    if missing:
        raise ValueError(f"Cannot balance missing training classes: {missing}")
    max_count = max(counts[action] for action in ACTIONS)
    weights = torch.tensor(
        [(max_count / counts[action]) ** power for action in ACTIONS],
        dtype=torch.float32,
        device=device,
    )
    return weights / weights.mean()


def classification_metrics(confusion: np.ndarray) -> dict[str, Any]:
    """Per-class precision/recall/F1 plus macro scores for imbalanced action data."""
    matrix = np.asarray(confusion, dtype=np.int64)
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    recall_values: list[float] = []
    for index, action in enumerate(ACTIONS):
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        true_positive = int(matrix[index, index])
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[action] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        if support:
            f1_values.append(f1)
            recall_values.append(recall)
    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "balanced_accuracy": float(np.mean(recall_values)) if recall_values else 0.0,
        "per_class": per_class,
    }


def _run_epoch(
    network: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float, np.ndarray]:
    training = optimizer is not None
    network.train(training)
    total_loss = 0.0
    total = 0
    correct = 0
    confusion = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = network(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        predictions = logits.argmax(dim=1)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total += batch_size
        correct += (predictions == labels).sum().item()
        for truth, prediction in zip(labels.detach().cpu().tolist(), predictions.detach().cpu().tolist()):
            confusion[truth, prediction] += 1
    return total_loss / max(total, 1), correct / max(total, 1), confusion


def train_model(
    data_root: str | Path,
    output_path: str | Path,
    *,
    image_size: int = 224,
    batch_size: int = 16,
    epochs: int = 12,
    learning_rate: float = 3e-4,
    validation_fraction: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
    pretrained: bool = True,
    device_name: str | None = None,
    horizontal_flip_probability: float = 0.25,
    color_jitter_strength: float = 0.10,
    class_balance_power: float = 0.5,
    init_checkpoint: str | Path | None = None,
    resume_existing: bool = False,
    max_action_frame_age_ms: float | None = 80,
) -> dict[str, Any]:
    """Fine-tune ResNet18 and overwrite the output only when validation macro F1 improves."""
    if image_size < 64 or batch_size < 1 or epochs < 1 or learning_rate <= 0:
        raise ValueError("image_size >= 64, batch_size >= 1, epochs >= 1, and learning_rate > 0 are required")
    if not 0.0 <= class_balance_power <= 0.5:
        raise ValueError("class_balance_power must be between 0 and 0.5")
    _set_seed(seed)
    samples, warnings = load_samples(data_root, max_action_frame_age_ms=max_action_frame_age_ms)
    train_samples, val_samples = split_by_session(samples, validation_fraction, seed)
    train_counts = Counter(sample.action for sample in train_samples)
    validation_counts = Counter(sample.action for sample in val_samples)
    print("Training class counts: " + ", ".join(f"{action}={train_counts[action]}" for action in ACTIONS))
    print("Validation class counts: " + ", ".join(f"{action}={validation_counts[action]}" for action in ACTIONS))
    observation_sources = sorted({sample.capture_source for sample in train_samples})
    print("Observation sources: " + ", ".join(observation_sources))
    absent = [action for action in ACTIONS if train_counts[action] == 0]
    if absent:
        raise ValueError(f"Training split lacks classes {absent}; collect these actions in multiple sessions.")

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access CUDA; use --device cpu or install a CUDA build.")
    train_dataset = ParkourDataset(
        train_samples,
        image_size,
        training=True,
        horizontal_flip_probability=horizontal_flip_probability,
        color_jitter_strength=color_jitter_strength,
    )
    sample_weights = [1.0 / train_counts[sample.action] for sample in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        ParkourDataset(val_samples, image_size, training=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    network = create_model(pretrained=pretrained, trainable_blocks=2).to(device)
    previous_checkpoint: dict[str, Any] | None = None
    previous_best_score = -1.0
    previous_best_accuracy = -1.0
    if init_checkpoint:
        initialization = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(initialization, dict) or initialization.get("actions") != list(ACTIONS):
            raise ValueError("init_checkpoint is not a compatible parkour-ai checkpoint.")
        if initialization.get("backbone") not in (None, "resnet18"):
            raise ValueError(
                f"init_checkpoint uses backbone {initialization.get('backbone')!r}, expected 'resnet18'."
            )
        network.load_state_dict(initialization["state_dict"])
        if resume_existing:
            previous_checkpoint = initialization
            previous_macro = initialization.get("best_validation_macro_f1")
            previous_accuracy = initialization.get("best_validation_accuracy")
            previous_best_score = float(previous_macro) if previous_macro is not None else -1.0
            previous_best_accuracy = float(previous_accuracy) if previous_accuracy is not None else -1.0
            previous_validation_sessions = {
                str(session) for session in (initialization.get("validation_sessions") or [])
            }
            current_validation_sessions = {sample.session_id for sample in val_samples}
            if previous_validation_sessions and previous_validation_sessions.isdisjoint(
                current_validation_sessions
            ):
                # The old score was measured on a different held-out game. Keep its weights as the
                # initialization, but select the best epoch against the new validation session.
                print(
                    "Validation session changed since the existing best checkpoint; "
                    "starting a fresh best-score comparison for the current dataset."
                )
                previous_best_score = -1.0
                previous_best_accuracy = -1.0
            print(
                f"Continuing from best checkpoint {init_checkpoint}: "
                f"previous macro_f1={previous_best_score:.3f} accuracy={previous_best_accuracy:.3f}"
            )
            if initialization.get("image_size") not in (None, image_size):
                print(
                    f"Warning: checkpoint image_size={initialization.get('image_size')} "
                    f"differs from training image_size={image_size}; metrics are not directly comparable."
                )
            if initialization.get("crop_contract") not in (None, train_samples[0].crop_contract):
                print("Warning: checkpoint crop contract differs from the current dataset; fine-tuning will adapt.")
        else:
            print(f"Initialized weights from {init_checkpoint}")
    class_weights = compute_class_weights(train_counts, class_balance_power, device)
    train_criterion = nn.CrossEntropyLoss(weight=class_weights)
    validation_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in network.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    best_score = previous_best_score
    best_accuracy = previous_best_accuracy
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch_confusion: np.ndarray | None = None
    best_metrics: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    improved = False
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy, _ = _run_epoch(network, train_loader, train_criterion, optimizer, device)
        val_loss, val_accuracy, confusion = _run_epoch(network, val_loader, validation_criterion, None, device)
        metrics = classification_metrics(confusion)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
                "validation_macro_f1": metrics["macro_f1"],
                "validation_balanced_accuracy": metrics["balanced_accuracy"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs}: train loss={train_loss:.4f} acc={train_accuracy:.3f} | "
            f"val loss={val_loss:.4f} acc={val_accuracy:.3f} macro_f1={metrics['macro_f1']:.3f} "
            f"bal_acc={metrics['balanced_accuracy']:.3f}"
        )
        better = metrics["macro_f1"] > best_score + 1e-9 or (
            abs(metrics["macro_f1"] - best_score) <= 1e-9 and val_accuracy > best_accuracy
        )
        if better:
            best_score = metrics["macro_f1"]
            best_accuracy = val_accuracy
            best_metrics = metrics
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in network.state_dict().items()}
            best_epoch_confusion = confusion.copy()
            improved = True

    if resume_existing and not improved and previous_checkpoint is not None:
        print(
            f"No epoch beat the existing best checkpoint (macro_f1={previous_best_score:.3f}); "
            f"keeping {output_path} unchanged."
        )
        summary = dict(previous_checkpoint)
        summary["resumed_from"] = str(init_checkpoint)
        summary["previous_best_validation_macro_f1"] = previous_best_score
        summary["improved"] = False
        summary["last_training_history"] = history
        summary["last_train_sample_count"] = len(train_samples)
        summary["last_validation_sample_count"] = len(val_samples)
        return summary

    assert best_state is not None and best_epoch_confusion is not None and best_metrics is not None
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": best_state,
        "actions": list(ACTIONS),
        "image_size": image_size,
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "preprocessing": "letterbox-v1",
        "backbone": "resnet18",
        "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
        "resumed_from": str(init_checkpoint) if resume_existing else None,
        "previous_best_validation_macro_f1": previous_best_score if resume_existing else None,
        "improved": True,
        "augmentation": {
            "version": 2,
            "horizontal_flip_probability": horizontal_flip_probability,
            "color_jitter_strength": color_jitter_strength,
        },
        "class_counts": {
            "train": {action: train_counts[action] for action in ACTIONS},
            "validation": {action: validation_counts[action] for action in ACTIONS},
        },
        "class_balance_power": class_balance_power,
        "class_weights": {action: float(class_weights[index].item()) for index, action in enumerate(ACTIONS)},
        "max_action_frame_age_ms": max_action_frame_age_ms,
        "crop_contract": train_samples[0].crop_contract,
        "observation_sources": sorted({sample.capture_source for sample in train_samples}),
        "best_validation_accuracy": best_accuracy,
        "best_validation_macro_f1": best_score,
        "validation_metrics": best_metrics,
        "validation_confusion_matrix": best_epoch_confusion.tolist(),
        "history": history,
        "train_sample_count": len(train_samples),
        "validation_sample_count": len(val_samples),
        "train_sessions": sorted({sample.session_id for sample in train_samples}),
        "validation_sessions": sorted({sample.session_id for sample in val_samples}),
    }
    torch.save(checkpoint, output)
    print("\nConfusion matrix (rows=actual, columns=predicted; action order: " + ", ".join(ACTIONS) + ")")
    for row in best_epoch_confusion.tolist():
        print("  " + " ".join(f"{value:5d}" for value in row))
    print("\nPer-class validation metrics:")
    for action in ACTIONS:
        item = best_metrics["per_class"][action]
        print(
            f"  {action:<7} precision={item['precision']:.3f} recall={item['recall']:.3f} "
            f"f1={item['f1']:.3f} support={item['support']}"
        )
    baseline = validation_counts["nothing"] / max(1, len(val_samples))
    print(f"Always-nothing baseline accuracy: {baseline:.3f}")
    print(f"Macro F1: {best_metrics['macro_f1']:.3f}; balanced accuracy: {best_metrics['balanced_accuracy']:.3f}")
    for warning in warnings:
        print(f"Warning: {warning}")
    print(f"Best checkpoint saved to {output} (validation accuracy {best_accuracy:.3f})")
    return checkpoint


def load_model(checkpoint_path: str | Path, device_name: str | None = None) -> tuple[nn.Module, dict[str, Any], torch.device]:
    """Load the project's own checkpoint safely onto CPU or the requested accelerator."""
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or 'cuda'.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access CUDA.")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("actions") != list(ACTIONS):
        raise ValueError("Checkpoint format or action labels do not match this version of parkour-ai.")
    network = create_model(pretrained=False)
    network.load_state_dict(checkpoint["state_dict"])
    network.eval().to(device)
    return network, checkpoint, device


def predict_image(network: nn.Module, image: Image.Image, image_size: int, device: torch.device) -> tuple[str, float]:
    """Predict a single frame and return (action, probability)."""
    preprocess = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tensor = preprocess(letterbox(image.convert("RGB"), image_size)).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(network(tensor), dim=1)[0]
    index = int(probabilities.argmax().item())
    return ACTIONS[index], float(probabilities[index].item())
