"""
clip/clip_reward_model.py — Modèle de récompense basé sur CLIP (VLM-RL)

Architecture :
  CLIPEmbed   : encode une image RGB → vecteur normalisé
  CLIPReward  : compare l'embedding à des prompts cibles/baseline
  compute_rewards : applique le modèle sur un batch de frames (CPU→GPU→CPU)
"""

from typing import List, Optional, Tuple

import open_clip
import torch
import torch.nn as nn
from torch import Tensor

from clip.transform import image_transform


class CLIPEmbed(nn.Module):
    """Encode des images en embeddings CLIP normalisés."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model
        size = clip_model.visual.image_size
        self.transform = image_transform(size if isinstance(size, int) else size[0])

    @torch.inference_mode()
    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2)
        with torch.autocast("cuda", enabled=torch.cuda.is_available()):
            x = self.transform(x)
            x = self.clip_model.encode_image(x, normalize=True)
        return x


class CLIPReward(nn.Module):
    """
    Calcule une récompense scalaire à partir de l'embedding d'une image.

    Mode VLM-RL : score = cos_sim(image, prompt_positif) − cos_sim(image, prompt_négatif)
    """

    def __init__(self, model: CLIPEmbed,
                 target_prompts: Tensor,
                 baseline_prompts: Optional[Tensor] = None,
                 alpha: float = 0.5):
        super().__init__()
        self.embed = model
        targets = self._embed_text(target_prompts)
        self.register_buffer("targets", targets)

        if baseline_prompts is not None and len(baseline_prompts) > 0:
            baselines = self._embed_text(baseline_prompts)
            direction = targets - baselines
            self.register_buffer("baselines", baselines)
            proj = direction.T @ direction / torch.norm(direction) ** 2
            eye  = torch.eye(proj.shape[0], device=proj.device)
            self.register_buffer("projection", alpha * proj + (1 - alpha) * eye)
        else:
            self.projection = None

    def _embed_text(self, tokens: Tensor) -> Tensor:
        with torch.no_grad():
            x = self.embed.clip_model.encode_text(tokens).float()
        return x / x.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def forward(self, x: Tensor) -> Tensor:
        """VLM-RL : différence de similarité cosinus (target[0] vs target[1])."""
        x = x / x.norm(dim=-1, keepdim=True)
        scores = x @ self.targets.T          # [B, n_prompts]
        if scores.shape[1] >= 2:
            return scores[:, 0] - scores[:, 1]
        return scores[:, 0]

    def embed_images(self, x: Tensor) -> Tensor:
        return self.embed(x)

    @staticmethod
    def tokenize_prompts(prompts: List[str]) -> Tensor:
        return open_clip.tokenize(prompts)


# ──────────────────────────────────────────────
# Calcul de récompense sur un batch de frames
# ──────────────────────────────────────────────
@torch.no_grad()
def compute_rewards(model: CLIPReward, frames: Tensor, batch_size: int) -> Tensor:
    """
    Applique le modèle de récompense CLIP sur `frames` (CPU).
    Retourne un tenseur de récompenses sur CPU.
    """
    assert frames.device.type == "cpu"
    device = next(model.parameters()).device
    n = len(frames)
    rewards = torch.zeros(n)

    model.eval()
    for i in range(0, n, batch_size):
        batch = frames[i: i + batch_size].to(device)
        emb   = model.embed(batch)
        rewards[i: i + batch_size] = model(emb).cpu()

    return rewards