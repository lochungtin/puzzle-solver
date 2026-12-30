"""Read the piece photos, a batch at a time."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BATCH = 32  # photos in memory at a time, apart from those just read


def read_image(path):
    # imdecode copes with non-ASCII Windows paths, imread does not
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{path} is not a readable image")
    return image


def read_batches(folder):
    """(names, images) for the PNG files directly inside a folder, batch by batch.

    Decoding starts at once and carries on in the background, while the batches before
    are being worked on.
    """
    paths = sorted(Path(folder).glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no PNG files in {folder}")
    pool = ThreadPoolExecutor()
    jobs = [pool.submit(read_image, path) for path in paths]
    pool.shutdown(wait=False)

    def batches():
        for at in range(0, len(paths), BATCH):
            images = [job.result() for job in jobs[at : at + BATCH]]
            jobs[at : at + BATCH] = [None] * len(images)  # let go of the memory
            yield [path.stem for path in paths[at : at + BATCH]], images

    return batches()


def in_batches(images):
    """The same for photos already in memory, given as {name: image}."""
    names = list(images)
    for at in range(0, len(names), BATCH):
        batch = names[at : at + BATCH]
        yield batch, [images[name] for name in batch]
