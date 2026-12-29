"""How the AI uses its freedom to look and move."""

import random
from typing import Callable

from .episode import Episode, View

# Total uncertainty (entropy) of a guess based on some views; lower is better.
Uncertainty = Callable[[list[View]], float]


def spin(episode: Episode, views: int, start: float | None = None) -> None:
    """Look around in equal turns from the current heading."""
    heading = episode.heading if start is None else start
    for i in range(views):
        episode.turn_to(heading + 360 * i / views)
        episode.see()


def explore(
    episode: Episode,
    views_per_stop: int = 4,
    policy: str = "forward",
    uncertainty: Uncertainty | None = None,
    rng: random.Random | None = None,
) -> list[View]:
    """Collect views within the rules of the episode.

    ``forward`` walks away from the start and turns back only at a dead end. ``random``
    picks any link. ``curious`` glances along each link and follows the one that leaves
    the model least uncertain.
    """
    if policy not in ("forward", "random", "curious"):
        raise ValueError(f"Unknown policy '{policy}'")
    if policy == "curious" and uncertainty is None:
        raise ValueError("The 'curious' policy needs a model")
    if not episode.rules.rotate:
        episode.see()
        return episode.views
    rng = rng or random.Random()
    spin(episode, views_per_stop)
    while links := episode.links():
        fresh = [link for link in links if link.target not in episode.path] or links
        if policy == "random":
            chosen = rng.choice(links)
        elif policy == "curious" and len(fresh) > 1:
            chosen = min(fresh, key=lambda link: _glance(episode, link.heading, uncertainty))
        else:
            chosen = fresh[-1]
        episode.move(chosen)
        spin(episode, views_per_stop, start=chosen.heading)
    return episode.views


def _glance(episode: Episode, heading: float, uncertainty: Uncertainty) -> float:
    episode.turn_to(heading)
    view = episode.see()
    # What was seen while choosing is kept: the model has really looked there.
    return uncertainty([view])
