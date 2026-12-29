"""Pictures for the README: one real place seen in the three modes, with its credit."""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .episode import Episode
from .explore import explore
from .world import World

SIZE, GAP, LABEL = 240, 8, 30
# The Mapillary terms (section 11) ask for the logo next to pictures shown elsewhere.
LOGO = ("[![Mapillary](https://img.shields.io/badge/images-Mapillary-05CB63.svg"
        "?logo=mapillary&logoColor=white)](https://www.mapillary.com)")


def _picture(view) -> Image.Image:
    return Image.fromarray(view.image.permute(1, 2, 0).numpy())


def contact_sheet(world: World, output: Path, count: int = 24, seed: int = 0) -> list[str]:
    """Numbered pictures of random places that have room for three steps."""
    starts = [s for s in world.starts() if len(set(_walk(world, s).path)) == 4]
    if not starts:
        raise ValueError("No street has room for three steps: download more streets")
    chosen = random.Random(seed).sample(starts, min(count, len(starts)))
    columns = 6
    rows = -(-len(chosen) // columns)
    sheet = Image.new("RGB", (columns * (SIZE + GAP) + GAP, rows * (SIZE + GAP) + GAP), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(26)
    for i, place in enumerate(chosen):
        x, y = GAP + i % columns * (SIZE + GAP), GAP + i // columns * (SIZE + GAP)
        episode = Episode(world, place, "still", world.places[place].heading, size=SIZE)
        sheet.paste(_picture(episode.see()), (x, y))
        draw.rectangle((x, y, x + 44, y + 34), fill="black")
        draw.text((x + 22, y + 17), str(i + 1), fill="white", font=font, anchor="mm")
    sheet.save(output, quality=88)
    return chosen


def _walk(world: World, place: str) -> Episode:
    episode = Episode(world, place, "move", world.places[place].heading, size=SIZE)
    explore(episode, views_per_stop=1)
    return episode


def three_modes(world: World, place: str, output: Path) -> str:
    """Draw one place in the three modes and return the credit as Markdown."""
    heading = world.places[place].heading
    turning = Episode(world, place, "look", heading, size=SIZE)
    walk = _walk(world, place)
    rows = [
        ("still: one fixed picture", explore(Episode(world, place, "still", heading, size=SIZE))),
        ("look: turn around", explore(turning, 4)),
        ("move: up to 3 steps", walk.views),
    ]
    height = LABEL + SIZE + GAP
    sheet = Image.new("RGB", (4 * (SIZE + GAP) + GAP, 3 * height + GAP), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(18)
    for r, (label, views) in enumerate(rows):
        draw.text((GAP, r * height + GAP + 2), label, fill="#1c2430", font=font)
        for c, view in enumerate(views):
            sheet.paste(_picture(view), (GAP + c * (SIZE + GAP), r * height + LABEL + GAP))
    sheet.save(output, quality=90)
    authors = sorted({world.places[p].credit.rpartition("@")[2] for p in walk.path})
    links = ", ".join(f"[{i + 1}](https://www.mapillary.com/app/?pKey={p})"
                      for i, p in enumerate(walk.path))
    return (f"{LOGO}\n*Images from [Mapillary](https://www.mapillary.com), "
            f"[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), "
            f"by {', '.join('@' + a for a in authors)} (originals: {links}). Cropped and combined; "
            f"this picture is under the same licence.*")
