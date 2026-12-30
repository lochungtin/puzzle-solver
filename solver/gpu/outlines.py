"""Stages 1 to 4 on the GPU: 32 photos at a time."""

import cupy as cp
import numpy as np

from ..settings import Settings
from ..shapes import Edges, Shapes, complain
from .kernels import groups, kernels

CANDIDATES = 96  # corner candidates per piece, as in corners.cu
LARGEST = 4096  # pixels; outline.cu packs a row or column into 12 bits


class TooLarge(ValueError):
    """A photo has more pixels than the kernels can take."""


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
        raise TooLarge(f"photos may be at most {LARGEST} pixels across, not {max(tall, wide)}")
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


def measure(names, outlines, settings: Settings) -> Shapes:
    """Corners and labelled edges of closed outlines, given as trace() returns them."""
    points, start, length = outlines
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
    run.cut_edges(count, 256, outline, found, state, settings.flat_limit, corner, tilt, kind, span, height, curve)
    length = length.get()  # below 0 if there is no outline
    complain(names, np.where(length < 0, length, state.get()).tolist())
    edges = Edges(kind.get().ravel(), span.get().ravel(), height.get().ravel(), curve.get())
    margin = np.where(margin.get() < 1e29, margin.get(), np.inf)  # no runner-up at all
    return Shapes(list(names), outline.get(), corner.get(), tilt.get(), margin, edges)
