"""
clip/clip_rewarded_ppo.py — PPO avec récompense CLIP (VLM-RL)

Extension minimale de PPO :
  • Remplace le rollout buffer par CLIPRolloutBuffer
  • Après chaque rollout, recalcule les récompenses via CLIP
"""

import numpy as np
import open_clip
import torch
from box import Box
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv

from clip.clip_buffer import CLIPRolloutBuffer
from clip.clip_reward_model import CLIPEmbed, CLIPReward, compute_rewards
from config import CONFIG


class CLIPRewardedPPO(PPO):
    """PPO dont les récompenses dans le rollout buffer sont remplacées par CLIP."""

    def __init__(self, *, env, config: Box, inference_only: bool = False):
        self.config = config
        super().__init__(
            env=env,
            policy="MultiInputPolicy",
            tensorboard_log="tensorboard",
            seed=config.seed,
            **config.algorithm_params,
        )
        self.inference_only = inference_only
        if not inference_only:
            self._setup_model()
            self._load_clip()

    # ── Surcharge du buffer ──────────────────────────────────────
    def _setup_model(self):
        super()._setup_model()
        self.rollout_buffer = CLIPRolloutBuffer(
            self.n_steps,
            self.observation_space,
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
        )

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

    # ── Remplacement des récompenses dans le rollout buffer ──────
    def _compute_clip_rewards(self):
        buf = self.rollout_buffer
        frames = torch.from_numpy(np.array(buf.render_arrays))   # [N, H, W, 3]
        frames = frames[:, :, frames.shape[2] // 2:, :]          # moitié droite

        raw = compute_rewards(self.reward_model, frames, self.config.clip_reward_params.batch_size)
        raw = raw.numpy().reshape(-1, 1)

        raw = np.clip(raw, 0.0, 0.03)
        raw = 1.0 - (raw / 0.03)

        speeds     = np.array(buf.speeds)
        centering  = np.array(buf.centering_factors)
        angle      = np.array(buf.angle_factors)
        std_factor = np.array(buf.distance_std_factors)
        base       = np.array(buf.base_rewards).reshape(-1, 1)

        desired_speed = raw.flatten() * CONFIG.reward_params.target_speed
        r_speed = 1.0 - np.abs(speeds - desired_speed) / CONFIG.reward_params.target_speed
        rewards = (r_speed * centering * angle * std_factor).reshape(-1, 1)
        rewards = np.where(base < 0, base, rewards)

        print("CLIP rewards:", np.round(rewards.flatten(), 3).tolist())
        buf.clear_render_arrays()
        buf.rewards = rewards

    # ── Surcharge collect_rollouts ───────────────────────────────
    def collect_rollouts(self, env: VecEnv, callback: BaseCallback,
                         rollout_buffer: CLIPRolloutBuffer,
                         n_rollout_steps: int) -> bool:
        assert self._last_obs is not None
        self.policy.set_training_mode(False)
        rollout_buffer.reset()

        if self.use_sde:
            self.policy.reset_noise(env.num_envs)
        callback.on_rollout_start()

        n_steps = 0
        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)

            with torch.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()

            clipped = actions
            if isinstance(self.action_space, spaces.Box):
                clipped = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped)
            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            # Bootstrap timeout
            for idx, done in enumerate(dones):
                if (done
                        and infos[idx].get("terminal_observation") is not None
                        and infos[idx].get("TimeLimit.truncated", False)):
                    with torch.no_grad():
                        t_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                        rewards[idx] += self.gamma * self.policy.predict_values(t_obs)[0]

            rollout_buffer.add(self._last_obs, actions, rewards,
                               self._last_episode_starts, values, log_probs, infos)
            self._last_obs = new_obs
            self._last_episode_starts = dones

        with torch.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))

        if not self.inference_only:
            self._compute_clip_rewards()

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        callback.on_rollout_end()
        return True

    # ── Sauvegarde sans le modèle CLIP ──────────────────────────
    def save(self, *args, **kwargs):
        super().save(*args, exclude=["reward_model"], **kwargs)