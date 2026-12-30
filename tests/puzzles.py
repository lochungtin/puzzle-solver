"""Made-up puzzles, taken straight from outlines to shapes without any photos."""

import cupy as cp
import numpy as np
from synthetic import cut

from solver.settings import Settings
from solver.shapes import measure


def shapes_of(outlines, settings=Settings()):
    length = np.array([len(outline) for outline in outlines], np.int32)
    start = np.cumsum(length) - length
    points = cp.asarray(np.concatenate(outlines), np.float32)
    names = [str(i) for i in range(len(outlines))]
    return measure(names, points, cp.asarray(start, np.int32), cp.asarray(length), settings)


def make_puzzle(rows, cols, seed=0, noise=0.4, settings=Settings()):
    """(shapes, cells): the pieces, shuffled and turned, and the true (row, col) of each."""
    outlines, cells = cut(rows, cols, seed, noise)
    return shapes_of(outlines, settings), cells
