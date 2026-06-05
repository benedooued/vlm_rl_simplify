"""
clip/clip_rewarded_sac.py — SAC avec récompense CLIP (VLM-RL)

Extension minimale de SAC :
  • Remplace le replay buffer par CLIPReplayBuffer
  • Après chaque rollout, recalcule les récompenses via CLIP
  • Sauvegarde/chargement compatibles avec le SAC de base
"""

import numpy as np
import open_clip
import torch
from box import Box
from stable_baselines3 import SAC
from stable_baselines3.common.type_aliases import RolloutReturn

from clip.clip_buffer import CLIPReplayBuffer
from clip.clip_reward_model import CLIPEmbed, CLIPReward, compute_rewards
from config import CONFIG


class CLIPRewardedSAC(SAC):
    """SAC dont les récompenses en mémoire sont remplacées par des scores CLIP."""

    def __init__(self, *, env, config: Box, inference_only: bool = False):
        self.config = config
        super().__init__(
            env=env,
            policy="MultiInputPolicy",
            replay_buffer_class=CLIPReplayBuffer,
            tensorboard_log="tensorboard",
            seed=config.seed,
            **config.algorithm_params,
        )
        self.inference_only = inference_only
        if not inference_only:
            self._load_clip()
        self._prev_timesteps = 0

    # ── Chargement du modèle CLIP ────────────────────────────────
    def _load_clip(self):
        p = self.config.clip_reward_params
        model_name, pretrained = p.pretrained_model.split("/")
        clip_model = open_clip.create_model(model_name, pretrained=pretrained)
        embed = CLIPEmbed(clip_model)

        target_tokens   = CLIPReward.tokenize_prompts(p.target_prompts)
        baseline_tokens = CLIPReward.tokenize_prompts(p.baseline_prompts) \
                          if p.get("baseline_prompts") else None

        self.reward_model = CLIPReward(
            model=embed,
            target_prompts=target_tokens,
            baseline_prompts=baseline_tokens,
            alpha=p.get("alpha", 0.5),
        ).eval().to(self.device)

    # ── Remplacement des récompenses dans le buffer ──────────────
    def _compute_clip_rewards(self):
        buf = self.replay_buffer
        n_new = (self.num_timesteps - self._prev_timesteps) // self.env.num_envs
        pos   = buf.pos

        frames = torch.from_numpy(np.array(buf.render_arrays))  # [N, H, W, 3]
        # N'utiliser que la moitié droite (vue caméra spectateur)
        frames = frames[:, :, frames.shape[2] // 2:, :]

        raw = compute_rewards(self.reward_model, frames, self.config.clip_reward_params.batch_size)
        raw = raw.numpy().reshape(-1, 1)

        # Normalisation dans [0, 1]
        raw = np.clip(raw, 0.0, 0.03)
        raw = 1.0 - (raw / 0.03)

        # Récompense finale : vitesse × qualité de conduite
        speeds      = np.array(buf.speeds)
        centering   = np.array(buf.centering_factors)
        angle       = np.array(buf.angle_factors)
        std_factor  = np.array(buf.distance_std_factors)
        base        = np.array(buf.base_rewards).reshape(-1, 1)

        desired_speed = raw.flatten() * CONFIG.reward_params.target_speed
        r_speed = 1.0 - np.abs(speeds - desired_speed) / CONFIG.reward_params.target_speed
        rewards = (r_speed * centering * angle * std_factor).reshape(-1, 1)
        rewards = np.where(base < 0, base, rewards)   # conserver les pénalités

        print("CLIP rewards:", np.round(rewards.flatten(), 3).tolist())
        buf.clear_render_arrays()

        # Écriture dans le buffer (gestion du wrapping circulaire)
        if pos >= n_new:
            buf.rewards[pos - n_new: pos] = rewards
        else:
            split = n_new - pos
            buf.rewards[-split:] = rewards[:split]
            buf.rewards[:pos]    = rewards[split:]

    # ── Surcharge collect_rollouts ───────────────────────────────
    def collect_rollouts(self, *args, **kwargs) -> RolloutReturn:
        rollout = super().collect_rollouts(*args, **kwargs)
        if not self.inference_only:
            self._compute_clip_rewards()
            self._prev_timesteps = self.num_timesteps
        return rollout

    # ── Sauvegarde sans le modèle CLIP (trop lourd) ─────────────
    def save(self, *args, **kwargs):
        super().save(*args, exclude=["reward_model"], **kwargs)