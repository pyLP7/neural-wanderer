import pytest
from PIL import Image

from neural_wanderer.__main__ import main
from neural_wanderer.synthetic import make_world


def test_showcase_writes_picture_and_credit(tmp_path, capsys):
    make_world(tmp_path / "toy", streets=8)
    command = ["showcase", "--world", str(tmp_path / "toy"), "--output", str(tmp_path / "out")]
    assert main(command) == 0
    assert "--pick" in capsys.readouterr().out
    assert not (tmp_path / "out" / "street.jpg").exists()
    assert main([*command, "--pick", "2"]) == 0
    with Image.open(tmp_path / "out" / "street.jpg") as picture:
        assert picture.width > 900
    credit = (tmp_path / "out" / "credit.md").read_text()
    assert "logo=mapillary" in credit and "CC BY-SA 4.0" in credit and credit.count("pKey=") == 4
    assert main([*command, "--pick", "99"]) == 1


def test_streets_must_be_long_enough(tmp_path):
    make_world(tmp_path / "toy", streets=3, length=2)
    with pytest.raises(ValueError):
        from neural_wanderer.showcase import contact_sheet
        from neural_wanderer.world import World

        contact_sheet(World(tmp_path / "toy"), tmp_path / "x.jpg")
