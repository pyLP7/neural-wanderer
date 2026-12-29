import dataclasses

import numpy as np
import pytest
import torch
from PIL import Image

from neural_wanderer import geo
from neural_wanderer.__main__ import main
from neural_wanderer.episode import View
from neural_wanderer.guess import NeuralGuesser, decide
from neural_wanderer.model import Batch, ModelConfig, Wanderer
from neural_wanderer.train import losses

TINY = ModelConfig(backbone="resnet10t", image_size=32, width=32, heads=2, layers=1, max_views=6)


def view(seed=0, **pose):
    generator = torch.Generator().manual_seed(seed)
    return View(torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8, generator=generator), **pose)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return Wanderer(TINY, geo.to_latlon(torch.randn(12, 3))).eval()


def test_a_scene_does_not_depend_on_its_neighbours(model):
    short, long = [view(1)], [view(i, turn=i * 90.0, pitch=0.0) for i in range(4)]
    with torch.no_grad():
        alone = model(Batch.build([short], 6))
        together = model(Batch.build([long, short], 6))
    for a, b in zip(alone, together):
        assert torch.allclose(a[0], b[1], atol=1e-4)


def test_pose_matters_and_long_scenes_are_cut(model):
    with torch.no_grad():
        a = model(Batch.build([[view(1, compass=0.0)]], 6))[0]
        b = model(Batch.build([[view(1, compass=180.0)]], 6))[0]
        model(Batch.build([[view(i) for i in range(20)]], 6))
    assert not torch.allclose(a, b)


def test_every_parameter_learns(model):
    model.train()
    batch = Batch.build([[view(i, stop=1)] for i in range(4)], 6, geo.to_latlon(torch.randn(4, 3)))
    sum(losses(model, batch, 75.0)).backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_guess_prefers_the_crowd_over_the_peak():
    # One point has the highest probability, but most of the total sits in Italy.
    points = torch.tensor([[-33.0, 151.0], [45.4, 9.1], [44.5, 11.3], [41.9, 12.5]])
    guess = decide(points, torch.tensor([0.31, 0.23, 0.23, 0.23]).log())
    assert guess.lat > 40
    assert 0 < guess.expected_score < 5000


def test_checkpoint_round_trip(model, tmp_path):
    gallery = geo.to_latlon(torch.randn(50, 3))
    model.save(tmp_path / "m.pt", gallery=gallery, fov=80.0)
    guesser = NeuralGuesser(tmp_path / "m.pt", "cpu")
    assert guesser.fov == 80.0
    first = guesser.guess([view(1), view(2)])
    assert (first.lat, first.lon) in {tuple(p) for p in gallery.tolist()}
    assert guesser.uncertainty([view(1)]) > 0
    # Larger pictures, as in the game, are scaled down first.
    large = View(view(1).image.repeat_interleave(2, 1).repeat_interleave(2, 2))
    assert guesser._fit(large).image.shape == (3, 32, 32)
    assert guesser.guess([large]).lat <= 90
    with pytest.raises(ValueError):
        guesser.guess([])


def test_from_data_to_guess(tmp_path, capsys):
    """The commands that a user runs, one after the other."""
    world, output = str(tmp_path / "toy"), str(tmp_path / "run")
    assert main(["synthetic", "--world", world, "--streets", "60"]) == 0
    options = [f"--{k.replace('_', '-')}={v}" for k, v in dataclasses.asdict(TINY).items()]
    assert main(["train", "--world", world, "--output", output, "--epochs", "1", "--no-pretrained",
                 "--workers", "0", "--device", "cpu", "--views-per-stop", "2", *options]) == 0
    checkpoint = output + "/best.pt"
    assert main(["evaluate", "--world", world, "--model", checkpoint, "--limit", "8",
                 "--policy", "curious", "--device", "cpu"]) == 0
    assert "| move |" in capsys.readouterr().out
    photo = tmp_path / "photo.png"
    Image.fromarray(np.zeros((50, 80, 3), np.uint8)).save(photo)
    assert main(["guess", str(photo), "--model", checkpoint, "--device", "cpu"]) == 0
    assert "openstreetmap" in capsys.readouterr().out
    assert main(["guess", str(photo), "--model", "missing.pt"]) == 1
