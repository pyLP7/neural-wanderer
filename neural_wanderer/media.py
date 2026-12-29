"""Views from the user's own photos and videos, where the camera pose is unknown."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .episode import View

PHOTOS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEOS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def to_view(image: Image.Image, size: int) -> View:
    """Cut the central square: the model only knows square views."""
    square = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (size, size))
    return View(torch.from_numpy(np.array(square)).permute(2, 0, 1))


def from_video(path: str | Path, size: int, frames: int = 8) -> list[View]:
    """Frames at equal intervals over the whole video."""
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        # Two passes, because the frame count in the header is often missing or wrong.
        total = sum(1 for _ in video.decode(stream))
    if total == 0:
        raise ValueError(f"{path} contains no frames")
    wanted = set(np.linspace(0, total - 1, min(frames, total)).round().astype(int).tolist())
    with av.open(str(path)) as video:
        return [to_view(frame.to_image(), size)
                for i, frame in enumerate(video.decode(video=0)) if i in wanted]


def from_files(paths: list[str | Path], size: int, frames: int = 8) -> list[View]:
    """All the photos and videos of one scene. A folder stands for the files in it."""
    views = []
    for path in map(Path, paths):
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTOS | VIDEOS)
            views += from_files(files, size, frames)
        elif path.suffix.lower() in VIDEOS:
            views += from_video(path, size, frames)
        elif path.suffix.lower() in PHOTOS:
            with Image.open(path) as image:
                views.append(to_view(image, size))
        else:
            raise ValueError(f"{path}: use one of {', '.join(sorted(PHOTOS | VIDEOS))}")
    if not views:
        raise ValueError("No photos or videos found")
    return views
