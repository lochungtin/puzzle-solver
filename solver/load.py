"""Read the piece photos and prepare them for matching."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .edges import Piece, make_piece
from .outline import trace
from .settings import Settings


def read_image(path):
    # imdecode copes with non-ASCII Windows paths, imread does not
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{path} is not a readable image")
    return image


def write_image(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"could not encode {path}")
    data.tofile(str(path))


def load_images(folder):
    """{name: image} for the PNG files directly inside a folder."""
    paths = sorted(Path(folder).glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no PNG files in {folder}")
    with ThreadPoolExecutor() as pool:
        return dict(zip([p.stem for p in paths], pool.map(read_image, paths)))


def pieces_from_images(images, settings: Settings) -> list[Piece]:
    pieces, problems = [], []
    for name, image in images.items():
        try:
            outline = trace(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), settings)
            pieces.append(make_piece(name, outline, settings))
        except ValueError as error:
            problems.append(f"{name}: {error}")
    if problems:
        raise ValueError("could not read some pieces:\n  " + "\n  ".join(problems))
    return pieces
