"""Frozen SFT ResNet18 feature extractor for Stable-Baselines3 PPO."""

from __future__ import annotations

from pathlib import Path

import torch as th
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from parkour_ai.model import create_model


class SFTResNetFeatureExtractor(BaseFeaturesExtractor):
    """Use the trained SFT ResNet18 trunk as a frozen visual encoder."""

    def __init__(self, observation_space: spaces.Box, checkpoint_path: str | Path, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        checkpoint = th.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("actions") is None:
            raise ValueError(f"Not a compatible PARKOUR AI checkpoint: {checkpoint_path}")
        network = create_model(pretrained=False)
        network.load_state_dict(checkpoint["state_dict"])
        network.fc = th.nn.Identity()
        for parameter in network.parameters():
            parameter.requires_grad = False
        network.eval()
        self.network = network

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.network(observations)
