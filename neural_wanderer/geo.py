"""Distances, scores and the partition of the globe into cells."""

import torch
from torch import Tensor

EARTH_RADIUS_KM = 6371.0088
# Constant of the community formula for the score on the GeoGuessr world map.
SCORE_SCALE_KM = 1492.7
THRESHOLDS_KM = {"street": 1, "city": 25, "region": 200, "country": 750, "continent": 2500}


def to_xyz(latlon: Tensor) -> Tensor:
    """Degrees (..., 2) to unit vectors (..., 3): no seam at the date line."""
    lat, lon = torch.deg2rad(latlon).unbind(-1)
    return torch.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], dim=-1)


def to_latlon(xyz: Tensor) -> Tensor:
    x, y, z = torch.nn.functional.normalize(xyz, dim=-1).unbind(-1)
    return torch.rad2deg(torch.stack([torch.asin(z.clamp(-1, 1)), torch.atan2(y, x)], dim=-1))


def distance_km(a: Tensor, b: Tensor) -> Tensor:
    """Great-circle distance with broadcasting. Haversine stays exact at short range."""
    if a.device.type != "mps" and b.device.type != "mps":  # Apple GPUs have no float64
        a, b = a.double(), b.double()
    # Subtract the degrees first: this keeps short distances right in float32 too.
    d_lat, d_lon = torch.deg2rad(b - a).unbind(-1)
    lat1, lat2 = torch.deg2rad(a[..., 0]), torch.deg2rad(b[..., 0])
    h = torch.sin(d_lat / 2) ** 2 + lat1.cos() * lat2.cos() * torch.sin(d_lon / 2) ** 2
    return (2 * EARTH_RADIUS_KM * torch.asin(h.clamp(0, 1).sqrt())).float()


def score(distance: Tensor) -> Tensor:
    """GeoGuessr-style score: 5000 for a perfect guess, about 1840 at 1500 km."""
    return 5000 * torch.exp(-distance / SCORE_SCALE_KM)


def bearing(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Compass direction from a to b, in degrees."""
    p = torch.deg2rad(torch.tensor([a, b], dtype=torch.float64))
    (lat1, lon1), (lat2, lon2) = p
    d = lon2 - lon1
    y = d.sin() * lat2.cos()
    x = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * d.cos()
    return float(torch.rad2deg(torch.atan2(y, x)) % 360)


def build_cells(latlon: Tensor, max_places: int) -> Tensor:
    """Split the places until each cell has at most ``max_places``; return the centres.

    Dense regions get small cells and empty ones get none, so the classes stay balanced.
    """
    points = to_xyz(latlon.double())
    centres, stack = [], [points]
    while stack:
        cell = stack.pop()
        spread = cell.max(0).values - cell.min(0).values
        if len(cell) <= max_places or spread.max() < 1e-9:
            centres.append(cell.mean(0))
            continue
        order = cell[:, spread.argmax()].argsort()
        half = len(cell) // 2
        stack += [cell[order[:half]], cell[order[half:]]]
    return to_latlon(torch.stack(centres)).float()


def summary(distances: Tensor) -> dict[str, float]:
    """Metrics over a set of guesses."""
    result = {
        "score": score(distances).mean().item(),
        "median_km": distances.median().item(),
    }
    for name, limit in THRESHOLDS_KM.items():
        result[f"{name}_{limit}km_%"] = (distances <= limit).float().mean().item() * 100
    return result
