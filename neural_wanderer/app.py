"""Web page to try the model: your own photos and videos, or a game on a world."""

import random

import gradio as gr
import plotly.graph_objects as go
import torch

from . import geo
from .episode import Episode, RuleError
from .explore import explore
from .guess import Guess, Guesser
from .media import from_files
from .world import World

MODES = [
    ("Still picture", "still"),
    ("Turn around", "look"),
    ("Turn around and take 3 steps", "move"),
]


def draw_map(guess: Guess, answer=None, player=None) -> go.Figure:
    figure = go.Figure()
    size = 5 + 25 * (guess.probabilities / guess.probabilities.max()).sqrt()
    figure.add_scattergeo(
        lat=guess.points[:, 0].tolist(), lon=guess.points[:, 1].tolist(), mode="markers",
        name="Other candidates",
        marker={"size": size.tolist(), "color": "#f59e0b", "opacity": 0.3, "line": {"width": 0}},
    )

    def pin(point, name, colour, symbol):
        figure.add_scattergeo(lat=[point[0]], lon=[point[1]], mode="markers", name=name,
                              marker={"size": 14, "color": colour, "symbol": symbol})

    pin((guess.lat, guess.lon), "AI guess", "#dc2626", "circle")
    if player is not None:
        pin(player, "Your guess", "#2563eb", "circle")
    if answer is not None:
        pin(answer, "Real place", "#16a34a", "star")
    figure.update_geos(showcountries=True, showland=True, landcolor="#f1f5f9",
                       countrycolor="#94a3b8", projection_type="natural earth")
    figure.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=430,
                         legend={"orientation": "h"})
    return figure


def map_link(guess: Guess) -> str:
    point = f"{guess.lat:.4f}", f"{guess.lon:.4f}"
    return "https://www.openstreetmap.org/?mlat={0}&mlon={1}#map=6/{0}/{1}".format(*point)


def read_point(text: str) -> tuple[float, float] | None:
    """'45.46, 9.19' to numbers; None when empty."""
    if not text.strip():
        return None
    try:
        lat, lon = (float(part) for part in text.split(","))
    except ValueError:
        raise gr.Error("Write your guess as latitude, longitude, for example 45.46, 9.19") from None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise gr.Error("Latitude goes from -90 to 90 and longitude from -180 to 180")
    return lat, lon


def result_line(name: str, point, answer) -> str:
    distance = geo.distance_km(torch.tensor(point), answer)
    return f"**{name}**: {distance:,.0f} km away, **{geo.score(distance):,.0f}** points"


def build(guesser: Guesser, world: World | None = None) -> gr.Blocks:
    def guess_files(files):
        if not files:
            raise gr.Error("Add at least one photo or video")
        try:
            views = from_files(files, guesser.image_size)
        except ValueError as error:
            raise gr.Error(str(error)) from None
        guess = guesser.guess(views)
        shown = [v.image.permute(1, 2, 0).numpy() for v in views]
        link = map_link(guess)
        text = (f"### {guess.lat:.3f}, {guess.lon:.3f}\n[Open on the map]({link}) · "
                f"based on {len(views)} view(s)")
        return text, draw_map(guess), shown

    def show(episode: Episode):
        view = episode.see()
        links = episode.links()
        info = f"Steps left: **{episode.moves_left}** · views seen: **{len(episode.views)}**"
        if episode.rules.rotate:
            info = f"Heading **{episode.heading:.0f}°** · " + info
        steps = [
            gr.update(visible=i < len(links),
                      value=f"Step towards {links[i].heading:.0f}°" if i < len(links) else "")
            for i in range(2)
        ]
        turn = [gr.update(interactive=episode.rules.rotate) for _ in range(4)]
        return [episode, view.image.permute(1, 2, 0).numpy(), info, *steps, *turn]

    def new_game(mode):
        place = random.choice(world.split("test") or list(world.places))
        episode = Episode(world, place, mode, heading=random.uniform(0, 360),
                          size=max(448, guesser.image_size), fov=guesser.fov)
        return [*show(episode), "", None, None]

    def act(episode, action):
        if episode is None:
            raise gr.Error("Start a game first")
        try:
            action(episode)
        except RuleError as error:
            raise gr.Error(str(error)) from None
        return show(episode)

    def finish(episode, own, player):
        if episode is None:
            raise gr.Error("Start a game first")
        point = read_point(player)
        if own:
            views = list(episode.views)
        else:
            fresh = Episode(world, episode.start, episode.mode, heading=episode.first_heading,
                            size=guesser.image_size, fov=guesser.fov)
            views = explore(fresh, policy="curious", uncertainty=guesser.uncertainty)
        guess = guesser.guess(views)
        lines = [result_line("AI", (guess.lat, guess.lon), episode.answer)]
        if point:
            lines.append(result_line("You", point, episode.answer))
        lines.append(f"The AI used {len(views)} view(s). Image: "
                     f"{world.places[episode.start].credit}")
        shown = [v.image.permute(1, 2, 0).numpy() for v in views]
        return "\n\n".join(lines), draw_map(guess, episode.answer.tolist(), point), shown

    with gr.Blocks(title="Neural Wanderer") as page:
        gr.Markdown("# Neural Wanderer\nWhere on Earth is this?")
        with gr.Tab("Your photos or video"):
            gr.Markdown("One photo, several photos of the same place, or a short video in which "
                        "you turn around. Use pictures that you took or may use.")
            files = gr.File(file_count="multiple", label="Photos or video", type="filepath")
            button = gr.Button("Guess", variant="primary")
            text, plot = gr.Markdown(), gr.Plot(label="Map")
            used = gr.Gallery(label="What the model saw", columns=8, height=200, object_fit="contain")
            button.click(guess_files, files, [text, plot, used])
        if world is not None:
            with gr.Tab("Play against the AI"):
                episode = gr.State()
                with gr.Row():
                    mode = gr.Radio(MODES, value="look", label="Mode")
                    start = gr.Button("New place", variant="primary")
                scene, info = gr.Image(label="Scene", height=460), gr.Markdown()
                with gr.Row():
                    turns = [gr.Button(name) for name in ("◀ Left", "Right ▶", "▲ Up", "▼ Down")]
                with gr.Row():
                    steps = [gr.Button(visible=False), gr.Button(visible=False)]
                with gr.Row():
                    player = gr.Textbox(label="Your guess: latitude, longitude (optional)",
                                        placeholder="45.46, 9.19")
                    own = gr.Checkbox(label="The AI may only use the views that I looked at")
                end = gr.Button("Guess and reveal", variant="primary")
                outcome, answer_map = gr.Markdown(), gr.Plot(label="Map")
                seen = gr.Gallery(label="What the AI saw", columns=8, height=200, object_fit="contain")
                board = [episode, scene, info, *steps, *turns]
                start.click(new_game, mode, [*board, outcome, answer_map, seen])
                for control, (yaw, pitch) in zip(turns, ((-45, 0), (45, 0), (0, 20), (0, -20))):
                    control.click(
                        lambda e, y=yaw, p=pitch: act(
                            e, lambda x: x.turn_to(x.heading + y, x.pitch + p)),
                        episode, board)
                for i, control in enumerate(steps):
                    control.click(
                        lambda e, i=i: act(e, lambda x: x.move(x.links()[i])), episode, board)
                end.click(finish, [episode, own, player], [outcome, answer_map, seen])
    return page
