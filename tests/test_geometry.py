import math

import pytest
import torch

from neural_wanderer import geo
from neural_wanderer.pano import look


def test_known_distance_and_score():
    milan, rome = torch.tensor([45.4642, 9.19]), torch.tensor([41.9028, 12.4964])
    assert geo.distance_km(milan, rome).item() == pytest.approx(477, abs=2)
    assert geo.distance_km(milan, milan).item() == 0
    assert geo.score(torch.tensor(0.0)) == 5000
    # No seam at the date line.
    assert geo.distance_km(torch.tensor([0.0, 179.9]), torch.tensor([0.0, -179.9])) < 23


def test_xyz_round_trip():
    points = torch.tensor([[45.0, 9.0], [-33.0, 151.0], [0.0, -179.0]])
    assert torch.allclose(geo.to_latlon(geo.to_xyz(points)), points, atol=1e-3)


def test_bearing():
    assert geo.bearing((0, 0), (1, 0)) == pytest.approx(0)
    assert geo.bearing((0, 0), (0, 1)) == pytest.approx(90)
    assert geo.bearing((0, 0), (0, -1)) == pytest.approx(270)


def test_cells_follow_the_places():
    dense = torch.tensor([48.8, 2.3]) + torch.randn(400, 2) * 0.1
    sparse = torch.tensor([-25.0, 135.0]) + torch.randn(10, 2)
    cells = geo.build_cells(torch.cat([dense, sparse]), 50)
    near_paris = geo.distance_km(cells, torch.tensor([48.8, 2.3])) < 500
    assert near_paris.sum() > 4 and (~near_paris).sum() >= 1
    # Identical places cannot be split: this must end.
    assert len(geo.build_cells(torch.ones(100, 2), 10)) == 1


def marked_panorama():
    """Each quarter around the centre has its own red level; the sky is blue."""
    pano = torch.zeros(3, 180, 360, dtype=torch.uint8)
    for centre, level in ((180, 50), (270, 100), (0, 150), (90, 200)):
        for column in range(centre - 45, centre + 45):
            pano[0, :, column % 360] = level
    pano[2, :60] = 255
    return pano


@pytest.mark.parametrize("yaw, level", [(0, 50), (90, 100), (180, 150), (-90, 200), (450, 100)])
def test_look_turns_clockwise(yaw, level):
    view = look(marked_panorama(), yaw, fov=60, size=32)
    assert view.shape == (3, 32, 32)
    assert (view[0].float() - level).abs().max() <= 1


def test_look_up_shows_the_sky():
    assert look(marked_panorama(), 0, pitch=60, fov=40, size=16)[2].float().mean() > 250
    assert look(marked_panorama(), 0, pitch=-30, fov=40, size=16)[2].float().mean() < 5


def test_field_of_view():
    # At 90 degrees the edge of the image is 45 degrees from the centre.
    pano = torch.arange(360, dtype=torch.float).div(2).to(torch.uint8).expand(3, 180, 360)
    row = look(pano, 0, fov=90, size=101)[0, 50].float() * 2
    assert row[50] == pytest.approx(180, abs=2)
    assert row[-1] == pytest.approx(180 + math.degrees(math.atan(100 / 101)), abs=2)


def test_distances_without_float64(monkeypatch):
    """Apple GPUs refuse float64. Refuse it here too, and check that float32 is good enough."""

    class AppleTensor(torch.Tensor):
        device = property(lambda self: torch.device("mps"))

        def double(self):
            raise TypeError("no float64")

    def apple(*point):
        return torch.tensor(point).as_subclass(AppleTensor)

    assert geo.distance_km(apple(45.4642, 9.19), apple(41.9028, 12.4964)).item() == pytest.approx(477, abs=2)
    # About 30 metres, next to the date line.
    step = geo.distance_km(apple(45.0, 179.0), apple(45.00027, 179.0)).item()
    assert step == pytest.approx(0.030, abs=0.001)
