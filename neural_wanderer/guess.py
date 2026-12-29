"""From views to a point on the map."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torchvision.transforms.v2.functional import resize

from . import geo
from .episode import View
from .model import Batch, Wanderer, pick_device


@dataclass(frozen=True)
class Guess:
    lat: float
    lon: float
    expected_score: float  # what the model itself expects; not calibrated
    points: Tensor  # (K, 2) best candidates
    probabilities: Tensor  # (K,)


def decide(points: Tensor, log_probability: Tensor, top: int = 512) -> Guess:
    """Choose the candidate with the best expected score.

    The most probable point is a poor bet when the probability is spread over many points
    of another region, so weigh every candidate with the distance to all the others.
    """
    best = log_probability.topk(min(top, len(points)))
    points = points[best.indices].cpu()
    probabilities = best.values.softmax(0).cpu()
    expected = geo.score(geo.distance_km(points[:, None], points[None])) @ probabilities
    lat, lon = points[expected.argmax()].tolist()
    return Guess(lat, lon, expected.max().item(), points, probabilities)


class Guesser:
    """Something that assigns a log probability to points on Earth."""

    points: Tensor

    def log_probability(self, scenes: list[list[View]]) -> Tensor:
        """(scenes, points)"""
        raise NotImplementedError

    def guess(self, views: list[View]) -> Guess:
        return self.guess_many([views])[0]

    def guess_many(self, scenes: list[list[View]]) -> list[Guess]:
        if not all(scenes):
            raise ValueError("Each scene needs at least one view")
        return [decide(self.points, row) for row in self.log_probability(scenes)]

    def uncertainty(self, views: list[View]) -> float:
        """Entropy of the prediction, in nats."""
        log_p = self.log_probability([views])[0].log_softmax(0)
        return float(-(log_p.exp() * log_p).sum())


class NeuralGuesser(Guesser):
    """The model of this repository, loaded from a checkpoint."""

    def __init__(self, checkpoint, device: str = "auto"):
        self.device = pick_device(device)
        self.model, data = Wanderer.load(checkpoint, self.device)
        self.points = data["gallery"].to(self.device)
        self.image_size = self.model.config.image_size
        self.fov = data.get("fov", 90.0)
        with torch.no_grad():
            self._embeddings = torch.cat([self.model.places(p) for p in self.points.split(4096)])
            distance = [geo.distance_km(p[:, None], self.model.cells[None]).argmin(1)
                        for p in self.points.split(1024)]
            self._cell = torch.cat(distance)
            sizes = torch.bincount(self._cell, minlength=len(self.model.cells))
            self._log_size = sizes.clamp(min=1).log()[self._cell]

    def _fit(self, view: View) -> View:
        """The game shows larger pictures than the model was trained on."""
        if view.image.shape[-1] == self.image_size:
            return view
        size = [self.image_size, self.image_size]
        return replace(view, image=resize(view.image, size, antialias=True))

    @torch.no_grad()
    def log_probability(self, scenes: list[list[View]]) -> Tensor:
        scenes = [[self._fit(view) for view in views] for views in scenes]
        batch = Batch.build(scenes, self.model.config.max_views).to(self.device)
        logits, embeddings = self.model(batch)
        # The cell gives the region; the similarity refines the position. A cell shares its
        # probability among its points, so crowded cells get no advantage.
        region = logits.log_softmax(-1)[:, self._cell] - self._log_size
        return region + self.model.similarity(embeddings, self._embeddings).log_softmax(-1)


class GeoCLIPGuesser(Guesser):
    """Ready-made baseline: GeoCLIP (NeurIPS 2023). It needs no training.

    GeoCLIP reads one picture. Several views are combined by averaging their embeddings,
    so it ignores where each view was pointing.
    """

    image_size = 336
    fov = 90.0

    def __init__(self, device: str = "auto", **options):
        if not hasattr(torch.jit, "script"):
            # Recent PyTorch dropped TorchScript, which GeoCLIP only uses as a speed-up.
            torch.jit.script = lambda function: function
        from geoclip import GeoCLIP

        self.device = pick_device(device)
        self.model = GeoCLIP(**options).to(self.device).eval()
        self.points = self.model.gps_gallery
        with torch.no_grad():
            self._embeddings = torch.cat([
                torch.nn.functional.normalize(self.model.location_encoder(p), dim=1)
                for p in self.points.split(4096)
            ])

    @torch.no_grad()
    def log_probability(self, scenes: list[list[View]]) -> Tensor:
        rows = []
        for views in scenes:
            pixels = self.model.image_encoder.preprocess_image([v.image for v in views])
            features = self.model.image_encoder(pixels.to(self.device))
            features = torch.nn.functional.normalize(features, dim=1).mean(0)
            features = torch.nn.functional.normalize(features, dim=0)
            rows.append(self.model.logit_scale.exp() * self._embeddings @ features)
        return torch.stack(rows)


def load_guesser(name: str, device: str = "auto") -> Guesser:
    """``geoclip`` or the path of a checkpoint."""
    return GeoCLIPGuesser(device) if name == "geoclip" else NeuralGuesser(name, device)
