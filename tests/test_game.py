import random

import pytest

from neural_wanderer.episode import Episode, RuleError, limit
from neural_wanderer.evaluate import sample
from neural_wanderer.explore import explore
from neural_wanderer.synthetic import make_world
from neural_wanderer.world import World


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("world")
    make_world(folder, streets=60, length=5)
    return World(folder)


def test_still_allows_nothing(world):
    episode = Episode(world, "0_0", "still", size=16)
    with pytest.raises(RuleError):
        episode.turn_to(90)
    assert episode.links() == []
    with pytest.raises(RuleError):
        episode.move(world.links("0_0")[0])
    assert len(explore(episode)) == 1


def test_look_never_leaves_the_place(world):
    episode = Episode(world, "0_2", "look", heading=30, size=16)
    views = explore(episode, 4)
    assert [v.turn for v in views] == [0, 90, 180, 270]
    assert {v.stop for v in views} == {0} and episode.path == ["0_2"]
    with pytest.raises(RuleError):
        episode.move(world.links("0_2")[0])


@pytest.mark.parametrize("policy", ["forward", "random", "curious"])
def test_move_takes_three_steps(world, policy):
    for start in ("0_0", "0_2", "0_4"):
        episode = Episode(world, start, "move", size=16)
        explore(episode, 2, policy, lambda views: random.random(), random.Random(1))
        assert len(episode.path) == 4 and episode.moves_left == 0
        assert episode.start == start
        assert abs(episode.answer[0].item() - world.places[start].lat) < 1e-4
        if policy == "forward":
            assert len(set(episode.path)) == 4 or start == "0_2"


def test_cannot_jump(world):
    episode = Episode(world, "0_0", "move", size=16)
    with pytest.raises(RuleError):
        episode.move(world.links("0_3")[-1])


def test_links_point_along_the_street(world):
    south, north = world.links("0_2")
    assert south.target == "0_1" and abs(south.heading - 180) < 1
    assert north.target == "0_3" and min(north.heading, 360 - north.heading) < 1


def test_same_view_counts_once(world):
    episode = Episode(world, "0_0", "look", size=16)
    episode.see()
    episode.see()
    assert len(episode.views) == 1


def test_limit_keeps_first_and_last():
    assert limit(list(range(10)), 4) == [0, 3, 6, 9]
    assert limit([1, 2], 4) == [1, 2]


def test_splits_do_not_share_streets(world):
    parts = [world.split(name) for name in ("train", "val", "test")]
    assert sum(map(len, parts)) == len(world.places)
    streets = [{i.split("_")[0] for i in part} for part in parts]
    assert not (streets[0] & streets[1] or streets[0] & streets[2] or streets[1] & streets[2])


def test_sample_covers_all_positions_of_a_street(world):
    ids = list(world.places)
    chosen = sample(ids, len(ids) // 5)
    assert chosen == sample(ids, len(ids) // 5) and len(set(chosen)) == len(ids) // 5
    assert {i.split("_")[1] for i in chosen} == {"0", "1", "2", "3", "4"}
