"""Stages 1 to 4: photos -> outlines -> corners -> labelled edges, on the GPU.

Sides are numbered 0 to 3 clockwise, side 0 facing up once the piece's tilt is
removed. Edge `4 * piece + side` is the id used everywhere else.
"""

from dataclasses import dataclass

import cupy as cp
import numpy as np

from .gpu import groups, kernels
from .settings import Settings

FLAT, STUD, SOCKET = 0, 1, 2
KIND_NAMES = ("flat", "stud", "socket")
CANDIDATES = 96  # corner candidates per piece, as in corners.cu
LARGEST = 4096  # pixels; outline.cu packs a row or column into 12 bits


@dataclass
class Edges:
    """One row per edge id."""

    kind: np.ndarray
    length: np.ndarray  # corner to corner
    height: np.ndarray  # furthest distance from the corner-to-corner line
    curve: cp.ndarray  # (edges, points, 2); sockets reversed so partners run alike
    centred: cp.ndarray  # the same, with each curve's mean at the origin


@dataclass
class Shapes:
    """One row per piece."""

    names: list
    outline: cp.ndarray  # (pieces, points, 2) in photo pixels, clockwise
    corner: np.ndarray  # (pieces, 4): the outline point where each side starts
    tilt: np.ndarray  # degrees; turn by -tilt to square the piece up
    margin: np.ndarray  # how clearly the corners beat the runner-up
    edges: Edges

    def __len__(self):
        return len(self.names)

    def without(self, *pieces):
        """A copy with some pieces left out."""
        stay = np.setdiff1d(np.arange(len(self)), pieces)
        return join([self], stay)


def join(parts, stay=slice(None)):
    """Combine batches of pieces, optionally keeping only some of the rows."""

    def gather(get, per_piece=1):
        rows = [get(part) for part in parts]
        table = (np if isinstance(rows[0], np.ndarray) else cp).concatenate(rows)
        table = table.reshape(-1, per_piece, *table.shape[1:])[stay]
        return table.reshape(-1, *table.shape[2:])

    names = np.array([name for part in parts for name in part.names])[stay].tolist()
    edges = Edges(*(gather(lambda p, f=f: getattr(p.edges, f), 4) for f in Edges.__dataclass_fields__))
    return Shapes(names, *(gather(lambda p, f=f: getattr(p, f)) for f in ("outline", "corner", "tilt", "margin")), edges)


def read_shapes(batches, settings: Settings, gallery=None) -> Shapes:
    """Shapes of all the photos in (names, images) batches, as made by load.py.

    A gallery, if given, gets to draw each batch while its photos are on the GPU.
    """
    parts = []
    for names, images in batches:
        photos, outlines = trace(images, settings)
        parts.append(measure(names, *outlines, settings))
        if gallery:
            gallery.add(*photos, parts[-1])
    return join(parts)


# -------------------------------------------------------------------- outlines


def trace(images, settings: Settings):
    """Upload a batch of photos and trace the longest outline in each.

    The cut sits just above the background. An automatic cut lands near the grey of
    the piece's side wall and flips between the wall and the top face.
    Returns (photos and their sizes on the GPU, (points, start, length) of the outlines).
    """
    run, count = kernels(settings), len(images)
    shape = np.array([image.shape[:2] for image in images], np.int32)
    tall, wide = shape.max(0).tolist()
    if max(tall, wide) > LARGEST:
        raise ValueError(f"photos may be at most {LARGEST} pixels across, not {max(tall, wide)}")
    wide = -(-wide // 4) * 4  # the kernels take four pixels at a time
    photos = _upload(images, (count, tall, wide, 3))
    shape = cp.asarray(shape)

    pixels, rows = count * tall * wide, count * tall
    gray = cp.empty((count, tall, wide), np.uint8)
    soft = cp.empty_like(gray)
    run.to_gray(groups(pixels, 1024), 256, photos, gray, pixels // 4)
    run.blur(groups(pixels, 256), 256, gray, shape, tall, wide, pixels, soft)
    level = settings.threshold
    start = cp.empty(rows + 1, np.int32)
    run.count_segments(groups(rows, 4), 128, soft, shape, tall, wide, rows, level, start)
    run.running_total(1, 256, start, rows)
    total = int(start[-1])
    segment = cp.empty(total, np.uint32)
    where = cp.empty((count, tall, wide), np.int32)
    run.list_segments(groups(rows, 4), 128, soft, shape, tall, wide, rows, level, start, segment, where)
    scratch = cp.empty((7, total), np.int32)
    points = cp.empty((total, 2), np.float32)
    begin, length = cp.empty(count, np.int32), cp.empty(count, np.int32)
    run.trace(
        count, 256, soft, shape, tall, wide, level, segment, where, start, scratch, total, points, begin, length
    )
    return (photos, shape), (points, begin, length)


_staging = np.empty(0, np.uint8)


def _upload(images, shape):
    """Copy photos to the GPU by way of memory that is kept and reused: getting fresh
    memory for every batch would take longer than the copy itself."""
    global _staging
    size = int(np.prod(shape))
    if len(_staging) < size:
        _staging = np.frombuffer(cp.cuda.alloc_pinned_memory(size), np.uint8, size)
    host = _staging[:size].reshape(shape)
    for slot, image in zip(host, images):
        slot[: image.shape[0], : image.shape[1]] = image
    # This only starts the copy. trace() then waits for a result that depends on it, so
    # the copy is over before the next batch overwrites this memory.
    return cp.asarray(host)


def measure(names, points, start, length, settings: Settings) -> Shapes:
    """Closed outlines -> corners and labelled edges."""
    run, count, sigma = kernels(settings), len(names), settings.outline_smooth
    reach = int(4 * sigma) + 1 if sigma > 0 else 0
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / max(sigma, 1e-9)) ** 2)
    weight = cp.asarray(weight / weight.sum(), np.float32)
    outline = cp.zeros((count, settings.outline_points, 2), np.float32)
    run.tidy(count, 256, points, start, length, weight, reach, cp.empty(len(points) + count, np.float32), outline)

    found = cp.zeros((count, 4), np.int32)
    margin = cp.zeros(count, np.float32)
    state = cp.zeros(count, np.int32)
    penalties = cp.empty((count, CANDIDATES, CANDIDATES), np.float32)
    run.find_corners(count, 256, outline, settings.corner_min_turn, penalties, found, margin, state)

    corner, kind = cp.empty((count, 4), np.int32), cp.empty((count, 4), np.int32)
    tilt = cp.empty(count, np.float32)
    span, height = cp.empty((count, 4), np.float32), cp.empty((count, 4), np.float32)
    curve = cp.empty((4 * count, settings.curve_points, 2), np.float32)
    centred = cp.empty_like(curve)
    run.cut_edges(
        count, 256, outline, found, state, settings.flat_limit, corner, tilt, kind, span, height, curve, centred
    )
    _complain(names, length.get(), state.get())
    edges = Edges(kind.get().ravel(), span.get().ravel(), height.get().ravel(), curve, centred)
    margin = np.where(margin.get() < 1e29, margin.get(), np.inf)  # no runner-up at all
    return Shapes(list(names), outline, corner.get(), tilt.get(), margin, edges)


def _complain(names, length, state):
    reasons = {
        -1: "no outline found",
        -2: "the piece touches the edge of the image",
        -3: "more than one large outline",
        -10: "no four corners form a piece shape",
    }
    problems = []
    for name, a, b in zip(names, length.tolist(), state.tolist()):
        if a < 0:
            problems.append(f"{name}: {reasons[a]}")
        elif b < 0:
            problems.append(f"{name}: {reasons.get(b) or f'only {-4 - b} corner candidates'}")
    if problems:
        raise ValueError("could not read some pieces:\n  " + "\n  ".join(problems))
