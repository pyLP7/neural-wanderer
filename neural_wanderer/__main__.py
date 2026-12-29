"""Command line: ``python -m neural_wanderer --help``."""

import argparse
import json
import os
import sys
from dataclasses import fields
from pathlib import Path


def _options(parser, config_class, skip=()):
    """One command-line option per field of a configuration."""
    for item in fields(config_class):
        if item.name in skip:
            continue
        kind = argparse.BooleanOptionalAction if isinstance(item.default, bool) else None
        extra = {"action": kind} if kind else {"type": type(item.default)}
        parser.add_argument(f"--{item.name.replace('_', '-')}", default=item.default,
                            help=f"default: {item.default}", **extra)


def _pick(options, config_class):
    names = {f.name for f in fields(config_class)}
    return config_class(**{k: v for k, v in vars(options).items() if k in names})


def build_parser() -> argparse.ArgumentParser:
    from .model import ModelConfig
    from .train import TrainConfig

    parser = argparse.ArgumentParser(prog="neural_wanderer", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, text):
        return commands.add_parser(name, help=text, description=text)

    p = add("synthetic", "create a toy world to test the code")
    p.add_argument("--world", default="data/toy")
    p.add_argument("--streets", type=int, default=500)

    p = add("download", "download panoramas from Mapillary")
    p.add_argument("--world", default="data/world")
    p.add_argument("--streets", type=int, default=2000)
    p.add_argument("--list", help="fetch the streets of this list instead of random ones")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--token", default=os.environ.get("MAPILLARY_TOKEN"),
                   help="better: set the variable MAPILLARY_TOKEN")

    p = add("train", "train the model")
    p.add_argument("--world", default="data/world")
    p.add_argument("--output", default="runs/first")
    _options(p, TrainConfig)
    _options(p, ModelConfig)

    p = add("evaluate", "score a model in the three modes")
    p.add_argument("--world", default="data/world")
    p.add_argument("--model", required=True, help="checkpoint, or 'geoclip'")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--policy", default="forward", choices=["forward", "random", "curious"])
    p.add_argument("--limit", type=int, default=1000, help="number of places")
    p.add_argument("--json", help="also save the numbers here")
    p.add_argument("--device", default="auto")

    p = add("guess", "guess where photos or a video of one scene were taken")
    p.add_argument("files", nargs="+")
    p.add_argument("--model", default="geoclip", help="checkpoint, or 'geoclip'")
    p.add_argument("--device", default="auto")

    p = add("showcase", "make a picture of a place in the three modes, with its credit")
    p.add_argument("--world", default="data/world")
    p.add_argument("--pick", type=int, help="number of a place in the overview")
    p.add_argument("--seed", type=int, default=0, help="change it to see other places")
    p.add_argument("--output", default="showcase")

    p = add("app", "open the web page")
    p.add_argument("--model", default="geoclip", help="checkpoint, or 'geoclip'")
    p.add_argument("--world", help="adds the game against the AI")
    p.add_argument("--share", action="store_true", help="temporary public link (for Colab)")
    p.add_argument("--device", default="auto")
    return parser


def run(options) -> None:
    if options.command == "synthetic":
        from .synthetic import make_world

        make_world(options.world, options.streets)
        print(f"Toy world written to {options.world}")
    elif options.command == "download":
        from .mapillary import download, download_list

        if not options.token:
            raise ValueError("Set MAPILLARY_TOKEN: get a free token at "
                             "https://www.mapillary.com/dashboard/developers")
        if options.list:
            download_list(options.token, options.world, options.list, options.workers)
        else:
            download(options.token, options.world, options.streets, workers=options.workers)
    elif options.command == "train":
        from .model import ModelConfig
        from .train import TrainConfig, train
        from .world import World

        path = train(World(options.world), options.output, _pick(options, TrainConfig),
                     _pick(options, ModelConfig), log=lambda text: print(text, flush=True))
        print(f"Best model: {path}")
    elif options.command == "evaluate":
        from .evaluate import baseline, evaluate, table
        from .guess import load_guesser
        from .world import World

        world = World(options.world)
        guesser = load_guesser(options.model, options.device)
        rows = {"same point every time": baseline(world, options.split, options.limit)}
        rows |= evaluate(world, guesser, options.split, options.policy, limit=options.limit)
        print(table(rows))
        if options.json:
            Path(options.json).write_text(json.dumps(rows, indent=2))
    elif options.command == "guess":
        from .guess import load_guesser
        from .media import from_files

        guesser = load_guesser(options.model, options.device)
        views = from_files(options.files, guesser.image_size)
        found = guesser.guess(views)
        print(f"{found.lat:.4f}, {found.lon:.4f}  (from {len(views)} view(s))")
        print(f"https://www.openstreetmap.org/?mlat={found.lat:.4f}&mlon={found.lon:.4f}"
              f"#map=6/{found.lat:.4f}/{found.lon:.4f}")
    elif options.command == "showcase":
        from .showcase import contact_sheet, three_modes
        from .world import World

        world, output = World(options.world), Path(options.output)
        output.mkdir(parents=True, exist_ok=True)
        overview = output / "overview.jpg"
        chosen = contact_sheet(world, overview, seed=options.seed)
        if options.pick is None:
            print(f"Open {overview}, choose a number and run again with --pick NUMBER")
            return
        if not 1 <= options.pick <= len(chosen):
            raise ValueError(f"--pick goes from 1 to {len(chosen)}")
        credit = three_modes(world, chosen[options.pick - 1], output / "street.jpg")
        (output / "credit.md").write_text(credit + "\n", encoding="utf-8")
        print(f"Written: {output / 'street.jpg'} and {output / 'credit.md'}")
    elif options.command == "app":
        from .app import build
        from .guess import load_guesser
        from .world import World

        world = World(options.world) if options.world else None
        build(load_guesser(options.model, options.device), world).launch(share=options.share)


def main(arguments: list[str] | None = None) -> int:
    options = build_parser().parse_args(arguments)
    try:
        run(options)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
