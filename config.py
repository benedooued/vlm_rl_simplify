"""
config.py — Configuration centrale du projet PFE
Deux algorithmes disponibles : PPO et SAC (+ leurs variantes CLIP)
"""

import numpy as np
from box import Box


# ──────────────────────────────────────────────
# Paramètres de la politique (réseau de neurones)
# ──────────────────────────────────────────────
from utils import lr_schedule
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.preprocessing import get_flattened_obs_dim
import torch.nn as nn
import gymnasium as gym
import torch


class CustomCNN(nn.Module):
    """CNN pour traiter l'observation caméra segmentée (BEV)."""

    def __init__(self, input_shape, features_dim=256):
        super().__init__()
        n_channels = input_shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 8,  kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(8,          16, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(16,         32, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(32,         64, kernel_size=3, stride=2), nn.ReLU(),
            nn.Conv2d(64,        128, kernel_size=3, stride=2), nn.ReLU(),
            nn.Conv2d(128,       256, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros(1, *input_shape)).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, x):
        return self.linear(self.cnn(x))


class MultiInputExtractor(BaseFeaturesExtractor):
    """Extracteur multi-entrées : CNN pour seg_camera, Flatten pour le reste."""

    def __init__(self, observation_space: gym.Space, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        extractors, total = {}, 0
        for key, subspace in observation_space.spaces.items():
            if key == "seg_camera":
                extractors[key] = CustomCNN(subspace.shape, features_dim)
                total += features_dim
            else:
                extractors[key] = nn.Flatten()
                total += get_flattened_obs_dim(subspace)
        self.extractors = nn.ModuleDict(extractors)
        self._features_dim = total

    def forward(self, observations):
        return torch.cat(
            [ext(observations[k]) for k, ext in self.extractors.items()], dim=1
        )


# ──────────────────────────────────────────────
# Paramètres des algorithmes
# ──────────────────────────────────────────────
ALGORITHM_PARAMS = {
    "PPO": dict(
        device="cuda:0",
        learning_rate=lr_schedule(1e-4, 1e-6, 2),
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.05,
        n_epochs=10,
        n_steps=1024,
        policy_kwargs=dict(
            activation_fn=torch.nn.ReLU,
            net_arch=dict(pi=[500, 300], vf=[500, 300]),
            features_extractor_class=MultiInputExtractor,
            features_extractor_kwargs=dict(features_dim=256),
        ),
    ),
    "SAC": dict(
        device="cuda:0",
        learning_rate=lr_schedule(5e-4, 1e-6, 2),
        buffer_size=100_000,
        batch_size=64,
        ent_coef="auto",
        gamma=0.98,
        tau=0.02,
        train_freq=64,
        gradient_steps=64,
        learning_starts=10_000,
        use_sde=True,
        policy_kwargs=dict(
            log_std_init=-3,
            net_arch=[400, 300],
            features_extractor_class=MultiInputExtractor,
            features_extractor_kwargs=dict(features_dim=256),
        ),
    ),
}

# ──────────────────────────────────────────────
# Paramètres de récompense
# ──────────────────────────────────────────────
REWARD_PARAMS = {
    "default": dict(
        early_stop=True,
        min_speed=20.0,       # km/h — en dessous : pénalité linéaire
        max_speed=35.0,       # km/h — au-dessus  : terminal
        target_speed=25.0,    # km/h — vitesse idéale
        max_distance=3.0,     # m    — écart max du centre avant terminal
        max_std_center_lane=0.4,
        max_angle_center_lane=90,
        penalty_reward=-10,
    ),
}

# Paramètres CLIP (VLM-RL uniquement)
CLIP_PARAMS = dict(
    pretrained_model="ViT-B-32/openai",
    batch_size=64,
    alpha=0.5,
    target_prompts=["Two cars have collided with each other on the road",
                    "The road is clear with no car accidents"],
    baseline_prompts=[],
)

# ──────────────────────────────────────────────
# Espace d'état
# ──────────────────────────────────────────────
STATE = ["steer", "throttle", "speed", "waypoints", "seg_camera"]

# ──────────────────────────────────────────────
# Configurations finales
# ──────────────────────────────────────────────
_BASE = dict(
    state=STATE,
    action_smoothing=0.75,
    reward_fn="reward_fn5",
    reward_params=REWARD_PARAMS["default"],
    obs_res=(80, 120),
    seed=100,
    use_seg_bev=True,
    use_rgb_bev=False,
)

CONFIGS = {
    # ── Entraînement classique ──
    "ppo": {**_BASE, "algorithm": "PPO",      "algorithm_params": ALGORITHM_PARAMS["PPO"]},
    "sac": {**_BASE, "algorithm": "SAC",      "algorithm_params": ALGORITHM_PARAMS["SAC"]},

    # ── Entraînement avec récompense VLM (CLIP) ──
    "clip_ppo": {**_BASE, "algorithm": "CLIP-PPO", "algorithm_params": ALGORITHM_PARAMS["PPO"],
                 "clip_reward_params": CLIP_PARAMS, "use_rgb_bev": True},
    "clip_sac": {**_BASE, "algorithm": "CLIP-SAC", "algorithm_params": ALGORITHM_PARAMS["SAC"],
                 "clip_reward_params": CLIP_PARAMS, "use_rgb_bev": True},
}

# Singleton global
CONFIG = None


def set_config(name: str) -> Box:
    global CONFIG
    if name not in CONFIGS:
        raise ValueError(f"Config '{name}' inconnue. Choix : {list(CONFIGS)}")
    CONFIG = Box(CONFIGS[name], default_box=True)
    return CONFIG