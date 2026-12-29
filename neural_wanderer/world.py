"""A folder of panoramas that can be walked through.

Layout: ``places.jsonl`` with one place per line, and the images it points to. Places
that share a ``sequence`` were taken along the same street, in the order of ``position``.
"""

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from . import geo

INDEX = "places.jsonl"
MAX_LINK_KM = 0.12


@dataclass(frozen=True)
class Place:
    id: str
    image: str
    lat: float
    lon: float
    heading: float  # compass direction of the centre of the panorama
    sequence: str
    position: int
    credit: str = ""


@dataclass(frozen=True)
class Link:
    target: str
    heading: float


class World:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        index = self.folder / INDEX
        if not index.is_file():
            raise FileNotFoundError(f"{index} not found: download or generate a dataset first")
        with index.open(encoding="utf-8") as lines:
            self.places = {p.id: p for p in (Place(**json.loads(x)) for x in lines if x.strip())}
        self._streets = defaultdict(list)
        for place in sorted(self.places.values(), key=lambda p: p.position):
            self._streets[place.sequence].append(place)
        self.panorama = lru_cache(maxsize=64)(self._read)

    def _read(self, place_id: str) -> Tensor:
        with Image.open(self.folder / self.places[place_id].image) as image:
            return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)

    def latlon(self, ids: list[str] | None = None) -> Tensor:
        chosen = self.places.values() if ids is None else (self.places[i] for i in ids)
        return torch.tensor([(p.lat, p.lon) for p in chosen])

    def links(self, place_id: str) -> list[Link]:
        """Where one step along the street can lead."""
        here = self.places[place_id]
        street = self._streets[here.sequence]
        i = street.index(here)
        result = []
        for other in street[max(0, i - 1) : i] + street[i + 1 : i + 2]:
            a, b = (here.lat, here.lon), (other.lat, other.lon)
            if float(geo.distance_km(torch.tensor(a), torch.tensor(b))) <= MAX_LINK_KM:
                result.append(Link(other.id, geo.bearing(a, b)))
        return result

    def starts(self) -> list[str]:
        """The first place of every street."""
        return [street[0].id for street in self._streets.values()]

    def split(self, name: str) -> list[str]:
        """Ids of a split: train (80%), val (10%) or test (10%).

        Whole blocks of half a degree go to one split. Otherwise the model could recognise
        a street that it saw during training.
        """
        limits = {"train": (20, 100), "val": (0, 10), "test": (10, 20)}[name]
        result = []
        for street in self._streets.values():
            block = f"{street[0].lat // 0.5}/{street[0].lon // 0.5}"
            bucket = int(hashlib.md5(block.encode()).hexdigest(), 16) % 100
            if limits[0] <= bucket < limits[1]:
                result += [p.id for p in street]
        return result


def append_places(folder: Path, places: list[Place]) -> None:
    with (Path(folder) / INDEX).open("a", encoding="utf-8") as out:
        for place in places:
            out.write(json.dumps(asdict(place)) + "\n")
