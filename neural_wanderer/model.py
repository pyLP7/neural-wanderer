"""CNN per view, transformer across views, alignment with embeddings of places on Earth."""

import math
from dataclasses import asdict, dataclass

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import geo
from .episode import MODES, View, limit

MAX_STOPS = 1 + max(rules.moves for rules in MODES.values())
POSE_SIZE = 9


@dataclass
class ModelConfig:
    backbone: str = "convnext_tiny.fb_in22k"
    image_size: int = 224
    width: int = 512
    layers: int = 2
    heads: int = 8
    dropout: float = 0.1
    max_views: int = 24


def pose_features(view: View) -> list[float]:
    """Camera pose as numbers. The first number of each group says if the pose is known."""

    def angle(degrees: float | None) -> list[float]:
        if degrees is None:
            return [0.0, 0.0, 0.0]
        radians = math.radians(degrees)
        return [1.0, math.sin(radians), math.cos(radians)]

    return angle(view.turn) + angle(view.pitch) + angle(view.compass)


@dataclass
class Batch:
    """Views of several scenes in one list, so that short scenes cost less."""

    images: Tensor  # uint8 (N, 3, H, W)
    poses: Tensor  # (N, POSE_SIZE)
    stops: Tensor  # (N,)
    scene: Tensor  # (N,) index of the scene of each view
    slot: Tensor  # (N,) position of the view in its scene
    target: Tensor | None = None  # (B, 2) latitude and longitude

    @classmethod
    def build(cls, scenes: list[list[View]], max_views: int, target: Tensor | None = None):
        scenes = [limit(views, max_views) for views in scenes]
        flat = [(i, j, v) for i, views in enumerate(scenes) for j, v in enumerate(views)]
        return cls(
            torch.stack([v.image for _, _, v in flat]),
            torch.tensor([pose_features(v) for _, _, v in flat]),
            torch.tensor([min(v.stop, MAX_STOPS - 1) for _, _, v in flat]),
            torch.tensor([i for i, _, _ in flat]),
            torch.tensor([j for _, j, _ in flat]),
            target,
        )

    def to(self, device) -> "Batch":
        moved = {k: v if v is None else v.to(device) for k, v in self.__dict__.items()}
        return Batch(**moved)


class PlaceEncoder(nn.Module):
    """Embedding of a point on the globe: random Fourier features at several scales."""

    def __init__(self, width: int, features: int = 128, scales: tuple = (1.0, 4.0, 16.0)):
        super().__init__()
        self.register_buffer("waves", torch.cat([torch.randn(features, 3) * s for s in scales]))
        self.net = nn.Sequential(
            nn.Linear(3 + 2 * len(self.waves), 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, latlon: Tensor) -> Tensor:
        xyz = geo.to_xyz(latlon)
        phase = xyz @ self.waves.T
        return F.normalize(self.net(torch.cat([xyz, phase.sin(), phase.cos()], -1)), dim=-1)


class Wanderer(nn.Module):
    def __init__(self, config: ModelConfig, cells: Tensor, pretrained: bool = False):
        super().__init__()
        self.config = config
        self.backbone = timm.create_model(config.backbone, pretrained=pretrained, num_classes=0)
        data = timm.data.resolve_model_data_config(self.backbone)
        self.register_buffer("mean", torch.tensor(data["mean"]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(data["std"]).view(1, 3, 1, 1) * 255)
        self.register_buffer("cells", cells.float())
        width = config.width
        self.project = nn.Sequential(
            nn.LayerNorm(self.backbone.num_features), nn.Linear(self.backbone.num_features, width)
        )
        self.pose = nn.Sequential(nn.Linear(POSE_SIZE, width), nn.GELU(), nn.Linear(width, width))
        self.stop = nn.Embedding(MAX_STOPS, width)
        self.summary = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width,
            config.heads,
            2 * width,
            config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.across_views = nn.TransformerEncoder(
            layer, config.layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.classify = nn.Linear(width, len(cells))
        self.embed = nn.Linear(width, width)
        self.places = PlaceEncoder(width)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Return the cell logits (B, cells) and the scene embeddings (B, width)."""
        images = (batch.images.float() - self.mean) / self.std
        tokens = self.project(self.backbone(images)) + self.pose(batch.poses) + self.stop(batch.stops)
        scenes, slots = int(batch.scene.max()) + 1, int(batch.slot.max()) + 1
        grid = tokens.new_zeros(scenes, slots, tokens.shape[-1])
        grid[batch.scene, batch.slot] = tokens
        empty = torch.ones(scenes, slots + 1, dtype=torch.bool, device=tokens.device)
        empty[:, 0] = False
        empty[batch.scene, batch.slot + 1] = False
        full = torch.cat([self.summary.expand(scenes, -1, -1), grid], dim=1)
        scene = self.across_views(full, src_key_padding_mask=empty)[:, 0]
        return self.classify(scene), F.normalize(self.embed(scene), dim=-1)

    def similarity(self, scenes: Tensor, places: Tensor) -> Tensor:
        return self.log_scale.exp().clamp(max=100) * scenes @ places.T

    def save(self, path, **extra) -> None:
        torch.save({"config": asdict(self.config), "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu") -> tuple["Wanderer", dict]:
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(ModelConfig(**data["config"]), data["state"]["cells"])
        model.load_state_dict(data["state"])
        return model.to(device).eval(), data


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
