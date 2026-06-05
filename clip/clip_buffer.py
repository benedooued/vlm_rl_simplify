"""
clip/clip_buffer.py — Buffers étendus pour stocker les frames BEV (CLIP)

CLIPRolloutBuffer  → pour PPO
CLIPReplayBuffer   → pour SAC
"""

from typing import Any, Dict, List, Union

import numpy as np
import torch as th
from gym import spaces
from stable_baselines3.common.buffers import DictReplayBuffer, DictRolloutBuffer


# ──────────────────────────────────────────────────────────
# Mixin partagé : stockage des méta-données par pas de temps
# ──────────────────────────────────────────────────────────
class _CLIPMixin:
    """Ajoute les listes de méta-données et les méthodes associées."""

    def _init_clip_lists(self):
        self.render_arrays:        List[np.ndarray] = []
        self.base_rewards:         List[float]      = []
        self.centering_factors:    List[float]      = []
        self.angle_factors:        List[float]      = []
        self.speeds:               List[float]      = []
        self.distance_std_factors: List[float]      = []

    def _append_clip_info(self, reward: float, infos: List[Dict]):
        info = infos[0]
        self.render_arrays.append(info["render_array"])
        self.base_rewards.append(reward)
        self.centering_factors.append(info["centering_factor"])
        self.angle_factors.append(info["angle_factor"])
        self.speeds.append(info["speed"])
        self.distance_std_factors.append(info["distance_std_factor"])

    def clear_render_arrays(self):
        self._init_clip_lists()


# ──────────────────────────────────────────────────────────
# Buffer Rollout (PPO)
# ──────────────────────────────────────────────────────────
class CLIPRolloutBuffer(_CLIPMixin, DictRolloutBuffer):
    def __init__(self, buffer_size, observation_space, action_space,
                 device="auto", gae_lambda=1.0, gamma=0.99, n_envs=1):
        super().__init__(buffer_size, observation_space, action_space,
                         device, gae_lambda, gamma, n_envs)
        self._init_clip_lists()

    def add(self, obs, action, reward, episode_start, value, log_prob, infos):
        super().add(obs, action, reward, episode_start, value, log_prob)
        self._append_clip_info(float(reward[0]), infos)


# ──────────────────────────────────────────────────────────
# Buffer Replay (SAC)
# ──────────────────────────────────────────────────────────
class CLIPReplayBuffer(_CLIPMixin, DictReplayBuffer):
    def __init__(self, buffer_size, observation_space, action_space,
                 device="auto", n_envs=1,
                 optimize_memory_usage=False, handle_timeout_termination=True):
        super().__init__(buffer_size, observation_space, action_space,
                         device, n_envs, optimize_memory_usage,
                         handle_timeout_termination)
        self._init_clip_lists()

    def add(self, obs, next_obs, action, reward, done, infos):
        super().add(obs, next_obs, action, reward, done, infos)
        self._append_clip_info(float(reward[0]), infos)