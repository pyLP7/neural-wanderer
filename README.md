<div align="center">

# Neural Wanderer

**Drop a neural network somewhere on Earth. Let it look around. Ask it where it is.**

[![tests](https://github.com/pyLP7/neural-wanderer/actions/workflows/tests.yml/badge.svg)](https://github.com/pyLP7/neural-wanderer/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)
![status: work in progress](https://img.shields.io/badge/status-work%20in%20progress-e0a800.svg)

[Try it](#try-it-in-five-minutes) · [Train it](#train-your-own-model) · [How it works](#how-it-works) · [Results](#results)

</div>

![Demo: a photo of a desert road goes in, and the guess lands 40 km from the real place, in Egypt](docs/demo.gif)

*One photo, no GPS data, a guess 40 km from the real place. This run uses the ready-made
[GeoCLIP](https://github.com/VicenteVivan/geo-clip) model. It is a good example, not the average: many
guesses are further off.*

[![Mapillary](https://img.shields.io/badge/images-Mapillary-05CB63.svg?logo=mapillary&logoColor=white)](https://www.mapillary.com)
*Photo by @toollateralus on [Mapillary](https://www.mapillary.com/app/?pKey=312737410440286),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Cropped; the animation is under the same licence.*

Inspired by the game GeoGuessr. One model plays three versions of the game:

| Mode | What the player may do | What the model gets |
|---|---|---|
| `still` | Look at one fixed picture | 1 view |
| `look` | Turn around, without moving | Several views from one spot |
| `move` | Turn around and take up to 3 steps | Several views from up to 4 spots |

![A country road with palms: one fixed picture, four directions from the same spot, and three steps along the road](docs/street_palms.jpg)

[![Mapillary](https://img.shields.io/badge/images-Mapillary-05CB63.svg?logo=mapillary&logoColor=white)](https://www.mapillary.com)
*Images from [Mapillary](https://www.mapillary.com), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), by @MuitoAlemdasFronteiras (originals: [1](https://www.mapillary.com/app/?pKey=790689020002541), [2](https://www.mapillary.com/app/?pKey=764525502875998), [3](https://www.mapillary.com/app/?pKey=784212564006035), [4](https://www.mapillary.com/app/?pKey=821062546942582)). Cropped and combined; this picture is under the same licence.*

<details>
<summary>Another place: a highway with red soil</summary>

![A highway with red soil: one fixed picture, four directions from the same spot, and three steps along the road](docs/street_highway.jpg)

[![Mapillary](https://img.shields.io/badge/images-Mapillary-05CB63.svg?logo=mapillary&logoColor=white)](https://www.mapillary.com)
*Images from [Mapillary](https://www.mapillary.com), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), by @Pardeep87042 (originals: [1](https://www.mapillary.com/app/?pKey=1100023135492722), [2](https://www.mapillary.com/app/?pKey=1070588715003136), [3](https://www.mapillary.com/app/?pKey=1503802163798266), [4](https://www.mapillary.com/app/?pKey=1388177622453237)). Cropped and combined; this picture is under the same licence.*

</details>

Where would you say these are? Palms, the colour of the soil, road markings and the position of the sun
are the kind of clues that the model has to learn.

> [!NOTE]
> **Work in progress.** The code is tested on a synthetic planet. No model trained on real streets
> is included yet: train your own, or start with the ready-made GeoCLIP baseline below.

## Try it in five minutes

You need Python 3.10 or later.

```bash
git clone https://github.com/pyLP7/neural-wanderer.git
cd neural-wanderer
pip install -e ".[all]"
python -m neural_wanderer app
```

This opens a web page at `http://127.0.0.1:7860` where you upload a photo, several photos of one
place, or a short video in which you turn around. It uses
[GeoCLIP](https://github.com/VicenteVivan/geo-clip), a published model that is already trained.
The first start downloads its image encoder, which is larger than 1 GB. A GPU is not needed.

The same from the command line:

```bash
python -m neural_wanderer guess holiday.jpg            # one picture
python -m neural_wanderer guess spin.mp4               # a video: turn around for 3 seconds
python -m neural_wanderer guess north.jpg east.jpg     # several pictures of one place
```

### Play against the AI

The game needs panoramas to walk through. Get a free token from the
[Mapillary dashboard](https://www.mapillary.com/dashboard/developers), then:

```bash
export MAPILLARY_TOKEN="MLY|..."        # Windows PowerShell: $env:MAPILLARY_TOKEN="MLY|..."
python -m neural_wanderer download --world data/world --list worlds/world_99.json
python -m neural_wanderer app --world data/world
```

[`worlds/world_99.json`](worlds/world_99.json) lists 99 streets on all inhabited continents, so everyone can compare
results on the same places. It holds only image ids: the pictures come from Mapillary with your own
token. Use `--streets 100` instead of `--list` to get other places.

Turn, take your steps, write your guess and see who was closer. By default the AI explores by
itself, under the same rules. You can also limit it to the views that you looked at.

### No token? Use the toy planet

```bash
python -m neural_wanderer synthetic --world data/toy
python -m neural_wanderer train --world data/toy --output runs/toy --no-pretrained \
    --backbone resnet10t --image-size 64 --width 128 --heads 4 \
    --places-per-cell 24 --smoothing-km 500 --lr 1e-3 --backbone-lr 1e-3 --epochs 3
python -m neural_wanderer app --model runs/toy/best.pt --world data/toy
```

This runs on a laptop without a GPU. It checks the installation, not the geography.

## Train your own model

[`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) does everything on a Colab GPU:
download, baseline, training, evaluation and game. On your own machine:

```bash
python -m neural_wanderer download --world data/world --streets 5000
python -m neural_wanderer train    --world data/world --output runs/first
python -m neural_wanderer evaluate --world data/world --model runs/first/best.pt
python -m neural_wanderer evaluate --world data/world --model geoclip
```

- An interrupted download continues when you run it again.
- The last two commands play the same places with your model and with GeoCLIP, so you can compare them.
- `python -m neural_wanderer train --help` lists every setting.

More streets help more than more epochs: the model can only recognise regions that it has seen.

## How it works

```mermaid
flowchart LR
    A[Views] --> B[CNN<br/>ConvNeXt]
    P[Heading, pitch,<br/>steps taken] --> C
    B --> C[Transformer<br/>across views]
    C --> D[Which cell<br/>of the globe?]
    C --> E[Similarity with<br/>place embeddings]
    D --> F[Best expected<br/>score]
    E --> F
    F --> G((Guess))
```

1. **CNN per view.** A ConvNeXt pretrained on ImageNet turns each picture into a vector.
2. **Camera pose.** Heading, pitch and number of steps are added when they are known. During training
   they are hidden at times, because your own photos come without them.
3. **Transformer across views.** It accepts any number of views, so one model covers the three modes.
4. **Cells.** The globe is split into cells with a similar number of training places: small where
   data is dense, large where it is sparse. Nearby cells count as partly right.
5. **Geospatial embeddings.** A second network turns coordinates into vectors. Training pulls a scene
   towards the vector of its place, as in CLIP.
6. **The guess.** The model does not pick the most probable point, but the one with the best
   *expected* score. When it hesitates between two regions, this is what a good player does.

In `move` mode the AI chooses its way with one of three policies: `forward`, `random`, or `curious`,
which glances along the street in both directions and follows the one that leaves it less uncertain.

**Score:** `5000 · exp(−distance / 1492.7 km)`, the formula that the community uses for the
GeoGuessr world map.

**Fair test:** whole areas of half a degree are kept apart for validation and test, so the model never
sees the same street in training.

## Results

**On real streets:** none yet. They will appear here after the first training on Mapillary, next to
those of GeoCLIP on the same places.

**On the toy planet:** a check that the code learns and that freedom to look around pays off.

| Mode | Mean score (max 5000) | Median error | Within 750 km |
|---|---:|---:|---:|
| Same point every time | 138 | 9683 km | 1% |
| `still` | 471 | 6808 km | 5% |
| `look` | 2891 | 559 km | 66% |
| `move` | 3701 | 414 km | 86% |

*716 test places that the model had never seen. A small network (ResNet-10, 64-pixel images) after 8
epochs on two CPU cores.*

![Views of the toy planet: sky, road, coloured houses and signs](docs/toy_views.png)

These are not real streets but drawings made by the code. The colour of the low rectangle, the "house",
gives the latitude. The colour of the high one, the "sign", gives the longitude. They always stand in
different directions, and in half of the streets the sign is missing at the first places. So one picture
shows at most one clue, turning can reveal both, and moving finds the hidden ones. The scores must rise
from one mode to the next, and they do.

## Where the pictures come from

**Mapillary, not Google Street View.** The
[Google Maps Platform terms](https://cloud.google.com/maps-platform/terms) (section 3.2.3) forbid
using its content to train, test or validate machine-learning models. Mapillary offers street-level
panoramas under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and the photographer
of each picture is stored in `places.jsonl`. Please credit them when you publish a picture.

To train on far more places in `still` mode only,
[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) is a good open dataset. This
repository does not read it yet.

## Limits

- Street-level pictures cover the world unevenly, and the model inherits this.
- It guesses regions, not addresses.
- Locating people from their pictures without consent can harm them. Use this on scenes, not on people.

## Development

```bash
pip install -e ".[all,dev]"
pytest
ruff check .
```

| File | Content |
|---|---|
| `episode.py`, `explore.py` | Rules of the three modes, and how the AI explores |
| `world.py`, `pano.py` | Walkable panoramas and the virtual camera |
| `model.py`, `train.py`, `evaluate.py` | The network, its training and its scores |
| `guess.py` | From views to coordinates, for this model and for GeoCLIP |
| `mapillary.py`, `synthetic.py` | Real data and the toy planet |
| `media.py`, `app.py` | Your photos and videos, and the web page |
| `showcase.py` | Pictures for this page, with their credits |

## Licence

The code is under the [MIT licence](LICENSE). The street pictures in
`docs/` come from Mapillary and are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
with the credits next to them. This is
an independent project, not affiliated with GeoGuessr, Google or Mapillary.
