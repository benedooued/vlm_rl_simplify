"""
clip/transform.py — Prétraitement des images pour CLIP
"""

from typing import Optional, Tuple

import torch
from torchvision.transforms import (
    CenterCrop, Compose, InterpolationMode, Normalize, Resize,
)
from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD


def image_transform(
    image_size: int,
    mean: Optional[Tuple[float, ...]] = None,
    std:  Optional[Tuple[float, ...]] = None,
):
    """Retourne le pipeline de prétraitement standard OpenAI/CLIP."""
    mean = mean or OPENAI_DATASET_MEAN
    std  = std  or OPENAI_DATASET_STD

    if not isinstance(mean, (list, tuple)): mean = (mean,) * 3
    if not isinstance(std,  (list, tuple)): std  = (std,)  * 3
    if isinstance(image_size, (list, tuple)) and image_size[0] == image_size[1]:
        image_size = image_size[0]

    def uint8_to_float(img: torch.Tensor) -> torch.Tensor:
        return img.to(torch.float32) / 255.0 if img.dtype == torch.uint8 else img

    return Compose([
        uint8_to_float,
        Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
        CenterCrop(image_size),
        Normalize(mean=mean, std=std),
    ])