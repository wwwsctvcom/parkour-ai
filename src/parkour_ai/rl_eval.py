"""Deterministic held-out evaluation for PPO checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch as th
from PIL import Image
from stable_baselines3.common.callbacks import BaseCallback

from parkour_ai.dataset import ACTIONS
from parkour_ai.model import classification_metrics
from parkour_ai.preprocess import letterbox

MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


class OfflineActionEvalCallback(BaseCallback):
    """Every ``eval_freq`` steps, compare PPO actions with held-out SFT labels."""

    def __init__(
        self,
        samples,
        output_path: str | Path,
        log_path: str | Path,
        *,
        image_size: int = 224,
        eval_freq: int = 2048,
        baseline_macro_f1: float | None = None,
    ) -> None:
        super().__init__()
        self.samples = list(samples)
        if not self.samples:
            raise ValueError("No held-out samples for PPO evaluation")
        self.output_path = Path(output_path)
        self.log_path = Path(log_path)
        self.image_size = image_size
        self.eval_freq = max(1, int(eval_freq))
        self.baseline = float(baseline_macro_f1) if baseline_macro_f1 is not None else -1.0
        self.best = self.baseline
        self.next_eval = self.eval_freq
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def _tensors(self) -> th.Tensor:
        rows = []
        for sample in self.samples:
            with Image.open(sample.image_path) as source:
                array = np.asarray(letterbox(source.convert("RGB"), self.image_size), dtype=np.float32)
            array = (array / 255.0 - MEAN) / STD
            rows.append(th.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))))
        return th.stack(rows).to(self.model.device)

    def _evaluate(self) -> dict:
        self.model.policy.set_training_mode(False)
        try:
            observations = self._tensors()
            with th.no_grad():
                features = self.model.policy.extract_features(observations)
                logits = self.model.policy.action_net(
                    self.model.policy.mlp_extractor.forward_actor(features)
                )
                predictions = logits.argmax(dim=1).cpu().tolist()
        finally:
            self.model.policy.set_training_mode(True)
        index = {action: position for position, action in enumerate(ACTIONS)}
        confusion = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)
        for sample, prediction in zip(self.samples, predictions):
            confusion[index[sample.action], int(prediction)] += 1
        return classification_metrics(confusion)

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.eval_freq
        metrics = self._evaluate()
        record = {
            "timesteps": int(self.num_timesteps),
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "baseline_macro_f1": self.baseline,
        }
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[RL eval] steps={self.num_timesteps} macro_f1={record['macro_f1']:.4f}")
        if record["macro_f1"] > self.best:
            self.best = record["macro_f1"]
            self.model.save(str(self.output_path))
            print(f"[RL eval] saved best PPO to {self.output_path}")
        return True
