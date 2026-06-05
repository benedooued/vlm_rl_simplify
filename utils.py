"""
utils.py — Utilitaires partagés

  • lr_schedule            : décroissance exponentielle du taux d'apprentissage
  • HParamCallback         : log des hyperparamètres dans TensorBoard
  • TensorboardCallback    : log des métriques custom en fin d'épisode
  • write_json             : sauvegarde de la config en JSON
"""

import json
import math
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import HParam


# ──────────────────────────────────────────────
# Planning du taux d'apprentissage
# ──────────────────────────────────────────────
def lr_schedule(initial: float, final: float, rate: float):
    """
    Décroissance exponentielle de `initial` à `final`.
    `rate` contrôle la rapidité (valeur haute = descente précoce).
    """
    def func(progress_remaining: float) -> float:
        if progress_remaining <= 0:
            return final
        return final + (initial - final) * (10 ** (rate * math.log10(progress_remaining)))
    func.__str__ = lambda: f"lr_schedule({initial}, {final}, {rate})"
    return func


# ──────────────────────────────────────────────
# Sauvegarde JSON de la config
# ──────────────────────────────────────────────
def write_json(config, path: str):
    serializable = {}
    for k, v in config.items():
        serializable[k] = str(v) if not isinstance(v, (int, float, bool, str)) else v
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=4)


# ──────────────────────────────────────────────
# Callbacks TensorBoard
# ──────────────────────────────────────────────
class HParamCallback(BaseCallback):
    """Enregistre les hyperparamètres dans l'onglet HPARAMS de TensorBoard."""

    def __init__(self, config):
        super().__init__()
        self.config = config

    def _on_training_start(self):
        hparams = {k: str(v) for k, v in self.config.items()}
        metrics = {"rollout/ep_len_mean": 0, "train/value_loss": 0}
        self.logger.record("hparams", HParam(hparams, metrics),
                           exclude=("stdout", "log", "json", "csv"))

    def _on_step(self) -> bool:
        return True


class TensorboardCallback(BaseCallback):
    """Log les métriques de l'environnement à chaque fin d'épisode."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        if not self.locals["dones"][0]:
            return True

        info = self.locals["infos"][0]
        metrics = {
            "custom/total_reward":    info["total_reward"],
            "custom/routes_completed":info["routes_completed"],
            "custom/total_distance":  info["total_distance"],
            "custom/avg_center_dev":  info["avg_center_dev"],
            "custom/avg_speed":       info["avg_speed"],
            "custom/mean_reward":     info["mean_reward"],
            "custom/collision_rate":  info["collision_rate"],
            "custom/collision_num":   info["collision_num"],
            "custom/episode_length":  info["episode_length"],
            "time/num_timesteps":     self.num_timesteps,
        }
        if info.get("collision_state"):
            metrics.update({
                "custom/CPS":               info["CPS"],
                "custom/CPM":               info["CPM"],
                "custom/collision_interval":info["collision_interval"],
                "custom/collision_speed":   info["collision_speed"],
            })

        for key, val in metrics.items():
            self.logger.record(key, val)

        # Récompenses récentes dans le replay buffer (SAC)
        if hasattr(self.model, "replay_buffer"):
            pos = self.model.replay_buffer.pos
            recent = self.model.replay_buffer.rewards[max(0, pos - 500): pos]
            self.logger.record("replay_buffer/mean_recent_rewards", float(np.mean(recent)))

        self.logger.dump(self.num_timesteps)
        return True