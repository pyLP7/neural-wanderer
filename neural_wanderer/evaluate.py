"""Play every place of a split in each mode and report the scores."""

import random

import torch

from . import geo
from .episode import MODES
from .guess import Guesser
from .train import Episodes, TrainConfig
from .world import World


def sample(ids: list[str], count: int) -> list[str]:
    """The same random choice every time. A regular step would follow the length of the
    streets and always pick the same position in them."""
    return ids if len(ids) <= count else random.Random(0).sample(ids, count)


def evaluate(world: World, guesser: Guesser, split: str = "test", policy: str = "forward",
             config: TrainConfig | None = None, limit: int = 1000, batch_size: int = 32) -> dict:
    """Metrics per mode, on the same places and first headings for every model."""
    ids = world.split(split)
    if not ids:
        raise ValueError(f"The '{split}' split is empty: use more data")
    ids = sample(ids, limit)
    config = config or TrainConfig(fov=guesser.fov)
    results = {}
    for mode in MODES:
        data = Episodes(world, ids, config, guesser.image_size, mode, policy,
                        guesser.uncertainty)
        distances = []
        for start in range(0, len(ids), batch_size):
            items = [data[i] for i in range(start, min(start + batch_size, len(ids)))]
            guesses = guesser.guess_many([views for views, _ in items])
            found = torch.tensor([(g.lat, g.lon) for g in guesses])
            distances.append(geo.distance_km(found, torch.stack([t for _, t in items])))
        results[mode] = geo.summary(torch.cat(distances)) | {"places": len(ids)}
    return results


def baseline(world: World, split: str = "test", limit: int = 1000) -> dict:
    """The best fixed guess: always the same point. Any useful model must beat it."""
    points = world.latlon(world.split("train"))
    points = points[torch.randperm(len(points), generator=torch.Generator().manual_seed(0))[:2000]]
    scores = geo.score(geo.distance_km(points[:, None], points[None])).mean(1)
    fixed = points[scores.argmax()]
    ids = sample(world.split(split), limit)
    return geo.summary(geo.distance_km(world.latlon(ids), fixed)) | {"places": len(ids)}


def table(rows: dict[str, dict]) -> str:
    """Markdown table."""
    columns = list(next(iter(rows.values())))
    lines = ["| mode | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for name, row in rows.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{row[c]:.0f}" if c in ("score", "median_km", "places") else f"{row[c]:.1f}"
            for c in columns) + " |")
    return "\n".join(lines)
