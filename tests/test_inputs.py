import io
import json
import random
import urllib.error
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neural_wanderer import mapillary
from neural_wanderer.media import from_files
from neural_wanderer.world import World

ROOT = Path(__file__).resolve().parent.parent


def test_video_and_folder(tmp_path):
    av = pytest.importorskip("av")
    with av.open(str(tmp_path / "turn.mp4"), "w") as video:
        stream = video.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(30):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 8, np.uint8), format="rgb24")
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    Image.new("RGB", (30, 20)).save(tmp_path / "photo.png")
    views = from_files([tmp_path / "turn.mp4"], 32, frames=5)
    levels = [v.image.float().mean().item() for v in views]
    assert len(views) == 5 and levels == sorted(levels) and levels[-1] - levels[0] > 200
    assert views[0].turn is None and views[0].image.shape == (3, 32, 32)
    assert len(from_files([tmp_path], 32, frames=5)) == 6
    with pytest.raises(ValueError):
        from_files([tmp_path / "notes.txt"], 32)


def test_balance_visits_every_region_first():
    seeds = [(48.0 + i / 1000, 2.0) for i in range(100)] + [(-30.0, 140.0), (10.0, 20.0)]
    order = mapillary.balance(seeds, random.Random(0))
    assert len(order) == 102 and {p[0] // 1 for p in order[:3]} == {48.0, -30.0, 10.0}


def test_tile_coordinates():
    mvt = pytest.importorskip("mapbox_vector_tile")
    features = [{"geometry": "POINT(2048 2048)", "properties": {"is_pano": True}},
                {"geometry": "POINT(10 10)", "properties": {"is_pano": False}}]
    tile = mvt.encode([{"name": "overview", "features": features}],
                      default_options={"y_coord_down": True})
    # The middle of the only tile of zoom 0 is on the equator, at longitude 0.
    [(lat, lon)] = mapillary.tile_points(tile, 0, 0, zoom=0)
    assert abs(lat) < 1e-6 and abs(lon) < 1e-6


@pytest.fixture
def fake_mapillary(monkeypatch):
    """Answers like the documented API, for one street with a picture every 5 metres."""
    step = 5 / 111_195
    street = [{"id": str(i), "sequence": "abc", "captured_at": i, "compass_angle": 90.0,
               "geometry": {"type": "Point", "coordinates": [9.0, 45.0 + i * step]}}
              for i in range(40)]
    picture = io.BytesIO()
    Image.new("RGB", (64, 32)).save(picture, "JPEG")
    asked = []

    def fetch(url, token=None, tries=4):
        asked.append(url)
        if "/images?" in url:
            return json.dumps({"data": street if "sequence_ids" in url else street[20:21]}).encode()
        if url.startswith("https://picture"):
            return picture.getvalue()
        return json.dumps({"thumb_1024_url": "https://picture/1", "is_pano": True,
                           "creator": {"username": "ada"}}).encode()

    monkeypatch.setattr(mapillary, "_fetch", fetch)
    monkeypatch.setattr(mapillary, "find_seeds", lambda *a, **k: [(45.0, 9.0), (45.5, 9.0)])
    return asked


def test_download_makes_a_walkable_world(tmp_path, fake_mapillary):
    assert mapillary.download("token", tmp_path, 1, workers=1, log=lambda text: None) == 1
    world = World(tmp_path)
    assert len(world.places) == 4
    middle = list(world.places)[1]
    assert len(world.links(middle)) == 2
    assert "@ada" in world.places[middle].credit
    # A second run has nothing left to do and repeats no picture.
    fake_mapillary.clear()
    mapillary.download("token", tmp_path, 1, workers=1, log=lambda text: None)
    assert fake_mapillary == [] and len(World(tmp_path).places) == 4


def test_errors_name_their_cause(monkeypatch):
    def broken(*args, **kwargs):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(mapillary.urllib.request, "urlopen", broken)
    monkeypatch.setattr(mapillary.time, "sleep", lambda seconds: None)
    with pytest.raises(mapillary.MapillaryError, match="no route to host"):
        mapillary._fetch("https://example.com")


def test_one_bad_tile_does_not_stop_the_search(tmp_path, monkeypatch):
    def fetch(url, token=None, tries=4):
        if "/5/3/" in url:
            raise mapillary.MapillaryError("HTTP 500")
        return b"tile"

    monkeypatch.setattr(mapillary, "_fetch", fetch)
    monkeypatch.setattr(mapillary, "tile_points", lambda content, x, y: [(0.0, float(x))])
    assert len(mapillary.find_seeds("t", tmp_path, 1, lambda text: None)) == 32 * 31
    monkeypatch.setattr(mapillary, "MAX_FAILED_TILES", 5)
    (tmp_path / "seeds.json").unlink()
    with pytest.raises(mapillary.MapillaryError):
        mapillary.find_seeds("t", tmp_path, 1, lambda text: None)


def test_shared_list_fetches_the_same_streets(tmp_path, monkeypatch):
    picture = io.BytesIO()
    Image.new("RGB", (64, 32)).save(picture, "JPEG")

    def fetch(url, token=None, tries=4):
        if url.startswith("https://picture"):
            return picture.getvalue()
        name = url.split("?")[0].rsplit("/", 1)[1]
        if name == "gone":
            raise mapillary.MapillaryError("HTTP 404")
        return json.dumps({"id": name, "sequence": name[0], "compass_angle": 10.0, "is_pano": True,
                           "thumb_1024_url": "https://picture/1",
                           "geometry": {"type": "Point", "coordinates": [9.0, 45.0]}}).encode()

    monkeypatch.setattr(mapillary, "_fetch", fetch)
    source, lines = tmp_path / "list.json", []
    source.write_text(json.dumps({"streets": [["a1", "a2"], ["b1", "gone"], ["c1", "c2"]]}))
    assert mapillary.download_list("t", tmp_path, source, 1, lines.append) == 2
    assert sorted(World(tmp_path).places) == ["a1", "a2", "c1", "c2"]
    assert "1 streets could not" in lines[-1]
    assert mapillary.download_list("t", tmp_path, source, 1, lines.append) == 2
    assert len(World(tmp_path).places) == 4


def test_published_list_is_valid():
    streets = json.loads((ROOT / "worlds" / "world_99.json").read_text())["streets"]
    ids = [i for street in streets for i in street]
    assert len(streets) == 99 and len(set(ids)) == len(ids) and all(i.isdigit() for i in ids)
