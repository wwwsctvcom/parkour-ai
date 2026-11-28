"""PPO with a frozen SFT policy as a KL anchor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
from torch.distributions import Categorical

from parkour_ai.model import create_model


class SFTAnchoredPPO(PPO):
    """PPO whose actor is regularized toward the supervised SFT policy."""

    def __init__(
        self,
        *args,
        reference_checkpoint: str | Path | None = None,
        kl_coef: float = 0.2,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.reference_checkpoint = str(reference_checkpoint) if reference_checkpoint else None
        self.kl_coef = float(kl_coef)
        self.reference_network = None
        if reference_checkpoint:
            checkpoint = th.load(str(reference_checkpoint), map_location="cpu", weights_only=True)
            network = create_model(pretrained=False)
            network.load_state_dict(checkpoint["state_dict"])
            for parameter in network.parameters():
                parameter.requires_grad = False
            network.eval().to(self.device)
            self.reference_network = network

    def _actor_logits(self, observations: th.Tensor) -> th.Tensor:
        features = self.policy.extract_features(observations)
        latent_pi = self.policy.mlp_extractor.forward_actor(features)
        return self.policy.action_net(latent_pi)

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        clip_range_vf = None
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses: list[float] = []
        pg_losses: list[float] = []
        value_losses: list[float] = []
        kl_losses: list[float] = []
        clip_fractions: list[float] = []
        approx_kl_divs: list[float] = []
        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = actions.long().flatten()

                features = self.policy.extract_features(rollout_data.observations)
                logits = self.policy.action_net(self.policy.mlp_extractor.forward_actor(features))
                distribution = Categorical(logits=logits)
                log_prob = distribution.log_prob(actions)
                entropy = distribution.entropy()
                values = self.policy.value_net(
                    self.policy.mlp_extractor.forward_critic(features)
                ).flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                values_pred = values
                if clip_range_vf is not None:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                entropy_loss = -th.mean(entropy)

                kl_loss = th.zeros((), device=self.device)
                if self.reference_network is not None:
                    with th.no_grad():
                        reference_logits = self.reference_network(rollout_data.observations)
                    kl_loss = th.distributions.kl_divergence(
                        distribution, Categorical(logits=reference_logits)
                    ).mean()
                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + self.kl_coef * kl_loss
                )

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(float(approx_kl_div))

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at epoch {epoch} due to reaching max KL: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

                pg_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropy_losses.append(float(entropy_loss.item()))
                kl_losses.append(float(kl_loss.item()))
                clip_fractions.append(float(th.mean((th.abs(ratio - 1) > clip_range).float()).item()))

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        )
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/kl_to_sft", np.mean(kl_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", float(loss.item()))
        self.logger.record("train/explained_variance", float(explained_var))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
