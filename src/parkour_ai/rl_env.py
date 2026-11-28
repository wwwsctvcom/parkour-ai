"""Gymnasium environment for PPO fine-tuning on a live MuMu game."""

from __future__ import annotations

import time
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from parkour_ai.coin_ocr import CoinReader, ScreenTextReader
from parkour_ai.dataset import ACTIONS
from parkour_ai.device import create_device
from parkour_ai.device.adb import AdbDevice
from parkour_ai.preprocess import crop_game_view, letterbox
from parkour_ai.window import focus_window

IMAGE_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
IMAGE_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


class SubwaySurferEnv(gym.Env):
    """One PPO step = one game screenshot, one action, coin/game-over reward."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any], sft_checkpoint: str) -> None:
        super().__init__()
        self.config = config
        self.sft_checkpoint = sft_checkpoint
        game = config.get("game", {})
        self.target_window_title = str(game.get("target_window_title", "MuMu"))
        self.capture, self.control = create_device(config)
        self.capture.connect()
        if self.control is not self.capture:
            self.control.connect()
        adb = config.get("adb", {})
        self.coin_device = AdbDevice(adb.get("path", "adb"), adb.get("serial"))
        self.coin_device.connect()
        coin = config.get("coin", {})
        self.coin_reader = CoinReader(
            coin.get("region", [0.786, 0.042, 0.195, 0.040]),
            normalized=bool(coin.get("normalized", True)),
            min_score=float(coin.get("min_score", 0.55)),
            confirm_score=float(coin.get("confirm_score", 0.90)),
            max_monotonic_jump=int(coin.get("max_monotonic_jump", 500)),
        )
        self.text_reader = ScreenTextReader()
        rl = config.get("rl", {})
        self.step_interval = float(rl.get("step_interval_ms", 120)) / 1000
        self.coin_poll_interval = float(rl.get("coin_poll_interval_ms", 500)) / 1000
        self.game_over_poll_interval = float(rl.get("game_over_poll_interval_ms", 500)) / 1000
        self.coin_reward_scale = float(rl.get("coin_reward_scale", 50.0))
        self.coin_max_delta = int(rl.get("coin_max_delta", 10))
        self.max_step_reward = float(rl.get("max_step_reward", 1.0))
        self.action_penalty = float(rl.get("action_penalty", 0.0))
        self.survival_reward = float(rl.get("survival_reward", 0.001))
        self.game_over_penalty = float(rl.get("game_over_penalty", -1.0))
        self.max_episode_steps = int(rl.get("max_episode_steps", 600))
        self.action_settings = config.get("actions", {})
        self.capture_region = game.get("capture_region")
        self.exclude_regions = game.get("exclude_regions") or []
        self.image_size = 224
        self.game_over_keywords = tuple(
            rl.get("game_over_keywords", ["新纪录", "最佳记录", "继续游戏", "免费重", "再来一次"])
        )
        self.start_keywords = tuple(rl.get("start_keywords", ["点击开跑", "点击开始", "开始游戏", "PLAY"]))
        self.skip_keywords = tuple(rl.get("skip_keywords", ["跳过", "关闭", "skip"]))
        self.start_tap = tuple(rl.get("start_tap", [0.594, 0.830]))
        self.back_presses = int(rl.get("back_presses", 5))
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(3, self.image_size, self.image_size), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.steps = 0
        self.last_coins: int | None = None
        self.pending_coins = 0
        self.last_coin_poll = 0.0
        self.last_game_over_poll = 0.0
        self.terminated = False

    def _observe(self) -> np.ndarray:
        image = self.capture.screenshot().convert("RGB")
        game = crop_game_view(image, self.capture_region, self.exclude_regions)
        array = np.asarray(letterbox(game, self.image_size), dtype=np.float32) / 255.0
        array = (array - IMAGE_MEAN) / IMAGE_STD
        return np.ascontiguousarray(array.transpose(2, 0, 1))

    def _tap(self, x: float, y: float) -> None:
        self.coin_device.tap(x, y)

    def _reset_ui(self) -> None:
        focus_window(self.target_window_title)
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            image = self.coin_device.screenshot().convert("RGB")
            skip = self.text_reader.find(image, self.skip_keywords)
            if skip is not None:
                self._tap(skip[1], skip[2])
                time.sleep(0.6)
                continue
            start = self.text_reader.find(image, self.start_keywords)
            if start is not None:
                self._tap(start[1], start[2])
                time.sleep(1.2)
                return
            self.coin_device.keyevent("BACK")
            time.sleep(0.5)
        self._tap(*self.start_tap)
        time.sleep(1.2)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._reset_ui()
        self.coin_reader.reset()
        self.steps = 0
        self.pending_coins = 0
        self.terminated = False
        self.last_coins = self._read_coins()
        self.last_coin_poll = time.monotonic()
        self.last_game_over_poll = time.monotonic()
        return self._observe(), {"coins": self.last_coins}

    def _read_coins(self) -> int | None:
        image = self.coin_device.screenshot().convert("RGB")
        return self.coin_reader.read(image)

    def _game_over(self, image: Image.Image) -> bool:
        return self.text_reader.find(image, self.game_over_keywords) is not None

    def step(self, action: int):
        name = ACTIONS[int(action)]
        if name != "nothing":
            if self.control.__class__.__name__ == "KeyboardDevice":
                focus_window(self.target_window_title)
            self.control.swipe(name, self.action_settings)
        time.sleep(self.step_interval)
        now = time.monotonic()
        reward = self.survival_reward
        if name != "nothing":
            reward -= self.action_penalty
        coin_delta = 0
        game_over = False
        if now - self.last_coin_poll >= self.coin_poll_interval:
            image = self.coin_device.screenshot().convert("RGB")
            coins = self.coin_reader.read(image)
            if coins is not None and self.last_coins is not None and coins >= self.last_coins:
                self.pending_coins += coins - self.last_coins
            if coins is not None:
                self.last_coins = coins
            released = int(np.clip(self.pending_coins, -self.coin_max_delta, self.coin_max_delta))
            self.pending_coins -= released
            coin_delta = released
            reward += released / self.coin_reward_scale
            self.last_coin_poll = now
            if now - self.last_game_over_poll >= self.game_over_poll_interval:
                game_over = self._game_over(image)
                self.last_game_over_poll = now
        if not game_over and now - self.last_game_over_poll >= self.game_over_poll_interval:
            image = self.coin_device.screenshot().convert("RGB")
            game_over = self._game_over(image)
            self.last_game_over_poll = now
        if game_over:
            reward += self.game_over_penalty
        reward = float(np.clip(reward, -self.max_step_reward, self.max_step_reward))
        self.steps += 1
        self.terminated = game_over
        truncated = self.steps >= self.max_episode_steps
        info = {
            "coins": self.last_coins,
            "coin_delta": coin_delta,
            "reward_coin_delta": coin_delta / self.coin_reward_scale,
            "action": name,
        }
        return self._observe(), reward, game_over, truncated, info

    def close(self) -> None:
        for provider in (self.control, self.capture):
            close = getattr(provider, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
