"""Train the model on a world: ``python -m neural_wanderer train --world data/world``."""

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from . import geo
from .episode import MODES, Episode, View
from .explore import explore
from .model import Batch, ModelConfig, Wanderer, pick_device
from .world import World


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 32
    lr: float = 3e-4
    backbone_lr: float = 3e-5
    weight_decay: float = 0.05
    warmup: float = 0.05  # share of the training
    places_per_cell: int = 50
    smoothing_km: float = 75.0  # nearby cells count as partly right
    views_per_stop: int = 4
    fov: float = 90.0
    workers: int = 2
    seed: int = 0
    device: str = "auto"
    pretrained: bool = True


class Episodes(Dataset):
    """Plays one episode per place, in a random mode or in a fixed one."""

    def __init__(self, world: World, ids: list[str], config: TrainConfig, size: int,
                 mode: str | None = None, policy: str = "forward", uncertainty=None):
        self.world, self.ids, self.config, self.size = world, ids, config, size
        self.mode, self.policy, self.uncertainty = mode, policy, uncertainty

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[list[View], Tensor]:
        training = self.mode is None
        # Fixed seeds keep the evaluation the same for every model.
        rng = random.Random(int(torch.randint(2**31, (1,))) if training else i)
        episode = Episode(
            self.world, self.ids[i], self.mode or rng.choice(list(MODES)),
            heading=rng.uniform(0, 360), fov=self.config.fov, size=self.size,
        )
        views = explore(episode, self.config.views_per_stop,
                        "random" if training else self.policy, self.uncertainty, rng)
        if training:
            views = _forget_pose(views, rng)
        return views, episode.answer


def _forget_pose(views: list[View], rng: random.Random) -> list[View]:
    """Hide the camera pose at times: photos and videos of users come without it."""
    no_compass, no_pose = rng.random() < 0.5, rng.random() < 0.25
    return [
        View(v.image, None if no_pose else v.turn, None if no_pose else v.pitch,
             None if no_pose or no_compass else v.compass, 0 if no_pose else v.stop)
        for v in views
    ]


def loader(data: Episodes, batch_size: int, max_views: int, shuffle: bool, workers: int):
    def collate(items):
        views, targets = zip(*items)
        return Batch.build(list(views), max_views, torch.stack(targets))

    return DataLoader(data, batch_size, shuffle=shuffle, num_workers=workers, collate_fn=collate,
                      drop_last=shuffle and len(data) > batch_size,
                      persistent_workers=workers > 0)


def losses(model: Wanderer, batch: Batch, smoothing_km: float) -> tuple[Tensor, Tensor]:
    """Loss of the cells and loss of the alignment between scenes and places."""
    logits, scenes = model(batch)
    distance = geo.distance_km(batch.target[:, None], model.cells[None])
    # Measured from the nearest cell, so sparse regions do not get a flat target.
    excess = distance - distance.min(1, keepdim=True).values
    cells = F.cross_entropy(logits, (-excess / smoothing_km).softmax(1))
    # Contrast with the other places of the batch and with random points of the training area.
    random_points = model.cells[torch.randint(len(model.cells), (256,), device=logits.device)]
    similarity = model.similarity(scenes, model.places(torch.cat([batch.target, random_points])))
    labels = torch.arange(len(scenes), device=logits.device)
    # Points closer than the smoothing distance are not wrong answers.
    points = torch.cat([batch.target, random_points])
    close = geo.distance_km(batch.target[:, None], points[None]) < smoothing_km
    close[labels, labels] = False
    contrast = F.cross_entropy(similarity.masked_fill(close, -1e4), labels)
    return cells, contrast


def train(world: World, output: str | Path, config: TrainConfig, model_config: ModelConfig,
          log=print) -> Path:
    from .evaluate import evaluate
    from .guess import NeuralGuesser

    torch.manual_seed(config.seed)
    random.seed(config.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = pick_device(config.device)
    ids = world.split("train")
    if len(ids) < config.batch_size:
        raise ValueError(f"Only {len(ids)} training places: use more data or a smaller batch")
    gallery = world.latlon(ids)
    cells = geo.build_cells(gallery, config.places_per_cell)
    model = Wanderer(model_config, cells, pretrained=config.pretrained).to(device)
    data = loader(Episodes(world, ids, config, model_config.image_size), config.batch_size,
                  model_config.max_views, True, config.workers)
    backbone = list(model.backbone.parameters())
    known = {id(p) for p in backbone}
    rest = [p for p in model.parameters() if id(p) not in known]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": config.backbone_lr}, {"params": rest, "lr": config.lr}],
        weight_decay=config.weight_decay)
    steps = config.epochs * len(data)
    warm = max(1, int(steps * config.warmup))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * s / steps))))
    amp = device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=amp and dtype == torch.float16)
    log(f"{len(ids)} places, {len(cells)} cells, {steps} steps on {device}")

    best, path = -1.0, output / "best.pt"
    for epoch in range(1, config.epochs + 1):
        model.train()
        start, totals = time.time(), torch.zeros(2)
        for batch in data:
            batch = batch.to(device)
            with torch.autocast(device.type, dtype, enabled=amp):
                parts = losses(model, batch, config.smoothing_km)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(sum(parts)).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            totals += torch.tensor([p.item() for p in parts])
        last = output / "last.pt"
        model.eval()
        model.save(last, gallery=gallery, fov=config.fov, epoch=epoch)
        results = evaluate(world, NeuralGuesser(last, config.device), "val", config=config)
        mean = sum(r["score"] for r in results.values()) / len(results)
        cell_loss, contrast = (totals / len(data)).tolist()
        log(f"epoch {epoch}: cells {cell_loss:.3f}, contrast {contrast:.3f}, val score "
            + ", ".join(f"{m} {r['score']:.0f}" for m, r in results.items())
            + f" ({time.time() - start:.0f} s)")
        if mean > best:
            best = mean
            path.write_bytes(last.read_bytes())
    return path
