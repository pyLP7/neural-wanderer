"""Look around inside an equirectangular (360 x 180 degree) panorama."""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor


@lru_cache(maxsize=8)
def _rays(size: int, fov: float) -> Tensor:
    """Directions of the pixels of a square pinhole camera: right, down, forward."""
    half = math.tan(math.radians(fov) / 2)
    axis = (torch.arange(size) + 0.5) / size * 2 * half - half
    down, right = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([right, down, torch.ones_like(right)], dim=-1)


def look(pano: Tensor, yaw: float, pitch: float = 0.0, fov: float = 90.0, size: int = 224) -> Tensor:
    """Perspective view of a uint8 panorama (3, H, W).

    ``yaw`` is measured clockwise from the centre of the panorama; a positive ``pitch``
    looks up. Returns a uint8 image (3, size, size).
    """
    right, down, forward = _rays(size, fov).unbind(-1)
    p = math.radians(pitch)
    down, forward = (
        down * math.cos(p) - forward * math.sin(p),
        down * math.sin(p) + forward * math.cos(p),
    )
    lon = torch.atan2(right, forward) + math.radians(yaw)
    lat = torch.atan2(-down, torch.hypot(right, forward))
    height, width = pano.shape[-2:]
    u = (lon / (2 * math.pi) + 0.5) % 1.0 * width
    v = (0.5 - lat / math.pi) * height
    # One extra column on each side lets the interpolation cross the seam.
    wide = torch.cat([pano[..., -1:], pano, pano[..., :1]], dim=-1).float()
    grid = torch.stack([(u + 1) / (width + 2) * 2 - 1, v / height * 2 - 1], dim=-1)
    view = F.grid_sample(
        wide[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False
    )[0]
    return view.round().clamp(0, 255).to(torch.uint8)
