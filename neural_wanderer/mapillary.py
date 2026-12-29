"""Download walkable 360-degree panoramas from Mapillary (images: CC BY-SA 4.0).

You need a free access token: https://www.mapillary.com/dashboard/developers
"""

import io
import json
import math
import random
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from . import geo
from .world import Place, append_places

GRAPH = "https://graph.mapillary.com"
TILES = "https://tiles.mapillary.com/maps/vtp/mly1_public/2"
FIELDS = "id,computed_geometry,geometry,computed_compass_angle,compass_angle,captured_at,sequence"
TILE_ZOOM = 5  # the deepest zoom of the world overview
MIN_STEP_KM, MAX_STEP_KM = 0.008, 0.1
DONE = "visited.txt"
MAX_FAILED_TILES = 50


class MapillaryError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _security() -> ssl.SSLContext:
    """Trust the certificates of the system: Python on a Mac and company networks need it."""
    try:
        import truststore
    except ImportError:
        return ssl.create_default_context()
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _fetch(url: str, token: str | None = None, tries: int = 4) -> bytes:
    headers = {"Authorization": f"OAuth {token}"} if token else {}
    reason = "unknown"
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60, context=_security()) as answer:
                return answer.read()
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise MapillaryError("Mapillary refused the request: check the access token") from None
            if error.code < 500 and error.code != 429:
                raise MapillaryError(f"Mapillary answered with HTTP {error.code}") from None
            reason = f"HTTP {error.code}"
        except OSError as error:
            reason = str(getattr(error, "reason", None) or error)
            if "CERTIFICATE_VERIFY_FAILED" in reason:
                raise MapillaryError(f"No secure connection to Mapillary: {reason}") from None
        if attempt + 1 < tries:
            time.sleep(2**attempt)
    raise MapillaryError(f"Mapillary did not answer ({reason})")


def _search(token: str, **query) -> list[dict]:
    url = f"{GRAPH}/images?{urllib.parse.urlencode({'fields': FIELDS, **query})}"
    return json.loads(_fetch(url, token)).get("data", [])


def tile_points(content: bytes, x: int, y: int, zoom: int = TILE_ZOOM) -> list[tuple[float, float]]:
    """Coordinates (lat, lon) of the panoramas in a tile of the overview."""
    import mapbox_vector_tile

    layer = mapbox_vector_tile.decode(content, default_options={"y_coord_down": True}).get("overview")
    if not layer:
        return []
    size, points = 2**zoom, []
    for feature in layer["features"]:
        if feature["properties"].get("is_pano") and feature["geometry"]["type"] == "Point":
            px, py = feature["geometry"]["coordinates"]
            lon = (x + px / layer["extent"]) / size * 360 - 180
            mercator = math.pi * (1 - 2 * (y + py / layer["extent"]) / size)
            points.append((math.degrees(math.atan(math.sinh(mercator))), lon))
    return points


def find_seeds(token: str, folder: Path, workers: int, log=print) -> list[tuple[float, float]]:
    """One list of areas with panoramas for the whole world, saved for the next run."""
    path = folder / "seeds.json"
    if path.is_file():
        return [tuple(p) for p in json.loads(path.read_text())]
    log("Looking for panoramas all over the world (about 1000 small requests)")

    def one(tile):
        x, y = tile
        url = f"{TILES}/{TILE_ZOOM}/{x}/{y}?access_token={urllib.parse.quote(token)}"
        try:
            content = _fetch(url)
        except MapillaryError as error:
            failed.append(str(error))
            if len(failed) > MAX_FAILED_TILES:
                raise
            return []
        return tile_points(content, x, y) if content else []

    failed: list[str] = []
    tiles = [(x, y) for x in range(2**TILE_ZOOM) for y in range(2**TILE_ZOOM)]
    with ThreadPoolExecutor(workers) as pool:
        seeds = []
        for done, points in enumerate(pool.map(one, tiles), 1):
            seeds += points
            if done % 128 == 0:
                log(f"  {done} / {len(tiles)}")
    if failed:
        log(f"{len(failed)} areas of the map skipped: {failed[-1]}")
    if not seeds:
        raise MapillaryError("No panoramas found in the overview tiles")
    path.write_text(json.dumps(seeds))
    return seeds


def balance(seeds: list[tuple[float, float]], rng: random.Random, block: float = 2.0) -> list:
    """Order the seeds so that every block of the globe comes once before any comes twice."""
    blocks = defaultdict(list)
    for lat, lon in seeds:
        blocks[(lat // block, lon // block)].append((lat, lon))
    for points in blocks.values():
        rng.shuffle(points)
    order, remaining = [], list(blocks.values())
    while remaining:
        rng.shuffle(remaining)
        order += [points.pop() for points in remaining]
        remaining = [points for points in remaining if points]
    return order


def _position(item: dict) -> tuple[float, float] | None:
    geometry = item.get("computed_geometry") or item.get("geometry")
    return (geometry["coordinates"][1], geometry["coordinates"][0]) if geometry else None


def pick_walk(items: list[dict], start_id: str, length: int) -> list[dict]:
    """Consecutive panoramas of a street, one step apart, around the start."""
    items = sorted((i for i in items if _position(i)), key=lambda i: i.get("captured_at", 0))
    ids = [i["id"] for i in items]
    if start_id not in ids:
        return []

    def step(a, b):
        return float(geo.distance_km(torch.tensor(_position(a)), torch.tensor(_position(b))))

    walk, first = [items[ids.index(start_id)]], ids.index(start_id)
    for candidates, append in ((items[first + 1 :], True), (items[:first][::-1], False)):
        for item in candidates:
            if len(walk) == length:
                break
            distance = step(walk[-1 if append else 0], item)
            if distance > MAX_STEP_KM:
                break
            if distance >= MIN_STEP_KM:
                walk.insert(len(walk) if append else 0, item)
    return walk


def _collect(token: str, folder: Path, seed: tuple[float, float], length: int) -> list[Place]:
    lat, lon = seed
    # The search area must stay below 0.01 square degrees.
    box = f"{lon - 0.02:.5f},{lat - 0.02:.5f},{lon + 0.02:.5f},{lat + 0.02:.5f}"
    found = _search(token, bbox=box, is_pano="true", limit=5)
    if not found:
        return []
    start = found[0]
    street = _search(token, sequence_ids=start["sequence"], limit=5000)
    walk = pick_walk(street, start["id"], length)
    return _save(token, folder, walk) if len(walk) >= 2 else []


def _save(token: str, folder: Path, walk: list[dict]) -> list[Place]:
    """Store the panoramas of a walk. Nothing is returned if one of them is not usable."""
    places = []
    for number, item in enumerate(walk):
        extra = json.loads(_fetch(
            f"{GRAPH}/{item['id']}?fields=thumb_1024_url,creator,is_pano", token))
        if not extra.get("is_pano") or "thumb_1024_url" not in extra:
            return []
        content = _fetch(extra["thumb_1024_url"])
        with Image.open(io.BytesIO(content)) as image:
            image.load()
            if abs(image.width / image.height - 2) > 0.05:
                return []  # not a full 360 x 180 panorama
        name = f"images/{item['id']}.jpg"
        (folder / name).write_bytes(content)
        position = _position(item)
        heading = item.get("computed_compass_angle")
        places.append(Place(
            item["id"], name, *position,
            float(heading if heading is not None else item.get("compass_angle") or 0.0) % 360,
            item["sequence"], number,
            f"Mapillary, CC BY-SA, by @{(extra.get('creator') or {}).get('username', 'unknown')}",
        ))
    return places


def download(token: str, folder: str | Path, streets: int, length: int = 4, workers: int = 16,
             seed: int = 0, log=print) -> int:
    """Add up to ``streets`` short walks. Run it again to continue after an interruption."""
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    index, visited_path = folder / "places.jsonl", folder / DONE
    have = set()
    if index.is_file():
        have = {json.loads(line)["sequence"] for line in index.read_text().splitlines() if line}
    visited = set(visited_path.read_text().split()) if visited_path.is_file() else set()
    order = balance(find_seeds(token, folder, workers, log), random.Random(seed))
    todo = [p for p in order if f"{p[0]:.5f},{p[1]:.5f}" not in visited]
    log(f"{len(have)} streets already here, {len(todo)} areas left to try")

    def one(point):
        try:
            return point, _collect(token, folder, point, length)
        except MapillaryError as error:
            if "token" in str(error):
                raise
            return point, []

    with ThreadPoolExecutor(workers) as pool, visited_path.open("a") as done:
        for start in range(0, len(todo), workers * 4):
            if len(have) >= streets:
                break
            for point, places in pool.map(one, todo[start : start + workers * 4]):
                done.write(f"{point[0]:.5f},{point[1]:.5f}\n")
                if places and places[0].sequence not in have and len(have) < streets:
                    append_places(folder, places)
                    have.add(places[0].sequence)
                    log(f"{len(have)} / {streets} streets")
            done.flush()
    return len(have)


def download_list(token: str, folder: str | Path, source: str | Path, workers: int = 16,
                  log=print) -> int:
    """Fetch exactly the streets of a shared list. Returns how many are in the folder."""
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    streets = json.loads(Path(source).read_text(encoding="utf-8"))["streets"]
    index, have = folder / "places.jsonl", set()
    if index.is_file():
        have = {json.loads(line)["id"] for line in index.read_text().splitlines() if line}
    todo = [ids for ids in streets if ids[0] not in have]
    present = len(streets) - len(todo)

    def one(ids):
        try:
            walk = [json.loads(_fetch(f"{GRAPH}/{i}?fields={FIELDS}", token)) for i in ids]
            return _save(token, folder, walk) if all(map(_position, walk)) else []
        except MapillaryError as error:
            if "token" in str(error) or "secure" in str(error):
                raise
            return []

    with ThreadPoolExecutor(workers) as pool:
        for places in pool.map(one, todo):
            if places:
                append_places(folder, places)
                present += 1
                log(f"{present} / {len(streets)} streets")
    if present < len(streets):
        log(f"{len(streets) - present} streets could not be fetched. Authors can remove their "
            "pictures; run the command again to retry")
    return present
