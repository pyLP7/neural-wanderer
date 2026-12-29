"""A toy planet for tests: small panoramas with known clues, made in seconds.

The colour of one house gives the latitude and the colour of one sign gives the longitude.
They stand in different directions, and in half of the streets the sign is missing at the
first places, so turning and moving both reveal something. A model that works must score
higher in ``look`` than in ``still``, and higher still in ``move``.
"""

import colorsys
import random
from pathlib import Path

import numpy as np
from PIL import Image

from .world import Place, append_places

HEIGHT, WIDTH = 128, 256


def _colour(value: float) -> np.ndarray:
    # Stop before red comes back, or both ends of the scale would look the same.
    return np.array(colorsys.hsv_to_rgb(0.8 * value, 1.0, 1.0)) * 255


def _paint(image, heading, half_width, top, bottom, colour):
    columns = np.arange(WIDTH) / WIDTH * 360
    near = np.abs((columns - heading + 180) % 360 - 180) < half_width
    image[top:bottom, near] = colour


def make_panorama(lat, lon, house, sign, noise) -> np.ndarray:
    """North is at the left edge. ``sign`` is None where there is no sign."""
    image = np.zeros((HEIGHT, WIDTH, 3))
    image[: HEIGHT // 2] = (150, 170, 190)
    image[HEIGHT // 2 :] = (90, 90, 90)
    _paint(image, house, 24, 48, 80, _colour((lat + 60) / 130))
    if sign is not None:
        _paint(image, sign, 24, 30, 58, _colour((lon + 180) / 360))
    return (image + noise.normal(0, 8, image.shape)).clip(0, 255).astype(np.uint8)


def make_world(folder: str | Path, streets: int = 500, length: int = 4, seed: int = 0) -> None:
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    rng, noise = random.Random(seed), np.random.default_rng(seed)
    places = []
    for s in range(streets):
        lat, lon = rng.uniform(-60, 70), rng.uniform(-180, 180)
        late = rng.random() < 0.5
        for i in range(length):
            house = rng.uniform(0, 360)
            hidden = late and i < length // 2
            sign = None if hidden else house + rng.uniform(90, 270)
            name = f"images/{s:05d}_{i}.png"
            Image.fromarray(make_panorama(lat, lon, house, sign, noise)).save(folder / name)
            # Steps of about 30 m to the north. The centre of the image looks south.
            places.append(Place(f"{s}_{i}", name, lat + i * 0.00027, lon, 180.0, str(s), i,
                                "synthetic"))
    (folder / "places.jsonl").unlink(missing_ok=True)
    append_places(folder, places)
