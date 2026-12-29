"""The rules of the game: what a player may do in each mode."""

from dataclasses import dataclass, field

import torch
from torch import Tensor

from .pano import look
from .world import Link, World


@dataclass(frozen=True)
class Rules:
    rotate: bool
    moves: int


MODES = {
    "still": Rules(rotate=False, moves=0),  # one fixed picture
    "look": Rules(rotate=True, moves=0),  # turn around, no steps
    "move": Rules(rotate=True, moves=3),  # turn around and take up to 3 steps
}
MAX_PITCH = 60.0


class RuleError(ValueError):
    """The action is not allowed in this mode."""


@dataclass(frozen=True)
class View:
    """One picture and what is known about the camera (None = unknown)."""

    image: Tensor  # uint8 (3, size, size)
    turn: float | None = None  # degrees clockwise from the first view
    pitch: float | None = None
    compass: float | None = None
    stop: int = 0  # number of steps taken before this view


@dataclass
class Episode:
    world: World
    place: str
    mode: str
    heading: float = 0.0
    pitch: float = 0.0
    fov: float = 90.0
    size: int = 224
    stop: int = 0
    views: list[View] = field(default_factory=list)

    def __post_init__(self):
        if self.mode not in MODES:
            raise RuleError(f"Unknown mode '{self.mode}'. Use one of {', '.join(MODES)}")
        self.start, self.first_heading = self.place, self.heading
        self.path = [self.place]

    @property
    def rules(self) -> Rules:
        return MODES[self.mode]

    @property
    def moves_left(self) -> int:
        return self.rules.moves - self.stop

    @property
    def answer(self) -> Tensor:
        """The starting point: this is what has to be guessed."""
        return self.world.latlon([self.start])[0]

    def turn_to(self, heading: float, pitch: float = 0.0) -> None:
        if not self.rules.rotate:
            raise RuleError(f"The camera is fixed in mode '{self.mode}'")
        self.heading = heading % 360
        self.pitch = max(-MAX_PITCH, min(MAX_PITCH, pitch))

    def links(self) -> list[Link]:
        return self.world.links(self.place) if self.moves_left > 0 else []

    def move(self, link: Link) -> None:
        """Take one step. Going back costs a step too."""
        if self.moves_left <= 0:
            raise RuleError(f"No steps left in mode '{self.mode}'")
        if link not in self.world.links(self.place):
            raise RuleError("There is no way to that place from here")
        self.place = link.target
        self.stop += 1
        self.path.append(self.place)

    def see(self) -> View:
        """The current view, remembered for the guess."""
        place = self.world.places[self.place]
        image = look(
            self.world.panorama(self.place),
            self.heading - place.heading,
            self.pitch,
            self.fov,
            self.size,
        )
        view = View(
            image, (self.heading - self.first_heading) % 360, self.pitch, self.heading, self.stop
        )
        last = self.views[-1] if self.views else None
        same = last and (last.compass, last.pitch, last.stop) == (view.compass, view.pitch, view.stop)
        if not same:
            self.views.append(view)
        return view


def limit(views: list[View], count: int) -> list[View]:
    """Keep at most ``count`` views, spread evenly from the first to the last."""
    if len(views) <= count:
        return views
    if count == 1:
        return views[:1]
    return [views[i] for i in torch.linspace(0, len(views) - 1, count).round().int().tolist()]
