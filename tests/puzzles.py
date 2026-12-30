"""Made-up puzzles, taken straight from outlines to shapes without any photos."""

from synthetic import cut

from solver.settings import Settings
from solver.shapes import measure


def shapes_of(outlines, settings=Settings()):
    return measure([str(i) for i in range(len(outlines))], [(outline, 0) for outline in outlines], settings)


def make_puzzle(rows, cols, seed=0, noise=0.4, settings=Settings()):
    """(shapes, cells): the pieces, shuffled and turned, and the true (row, col) of each."""
    outlines, cells = cut(rows, cols, seed, noise)
    return shapes_of(outlines, settings), cells
