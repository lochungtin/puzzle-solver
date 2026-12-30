"""Read the piece photos, a batch at a time."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BATCH = 32
WAITING = 400 * 2**20  # bytes of photos that may wait in memory for their turn


def read_image(path):
    # imdecode copes with non-ASCII Windows paths, imread does not
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{path} is not a readable image")
    return image


def read_batches(folder):
    """(names, images) for the PNG files directly inside a folder, batch by batch.

    Decoding starts at once and carries on in the background, while the batches before
    are being worked on. It only gets so far ahead that memory does not fill up.
    """
    paths = sorted(Path(folder).glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no PNG files in {folder}")
    first = read_image(paths[0])
    ahead = max(2 * BATCH, WAITING // first.nbytes)
    pool = ThreadPoolExecutor()
    jobs = deque(pool.submit(read_image, path) for path in paths[1:ahead])

    def batches():
        images = [first]
        try:
            for at in range(0, len(paths), BATCH):
                names = [path.stem for path in paths[at : at + BATCH]]
                images += [jobs.popleft().result() for _ in names[len(images) :]]
                jobs.extend(pool.submit(read_image, path) for path in paths[at + ahead : at + ahead + BATCH])
                yield names, images
                images = []
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    return batches()


def in_batches(images):
    """The same for photos already in memory, given as {name: image}."""
    names = list(images)
    for at in range(0, len(names), BATCH):
        batch = names[at : at + BATCH]
        yield batch, [images[name] for name in batch]
