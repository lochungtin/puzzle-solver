"""Made-up puzzles of any size, cut in the same style as the real one."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from solver.edges import make_edges, make_piece
from solver.outline import resample, tidy
from solver.settings import Settings


def _knob(start, stop, rng):
    """A joint from start to stop with a stud on its left-hand or right-hand side."""
    chord = stop - start
    length = np.hypot(*chord)
    along = chord / length
    away = np.array([along[1], -along[0]]) * rng.choice((-1, 1))
    mid = length * rng.uniform(0.42, 0.58)
    ball, tall = rng.uniform(34, 42), rng.uniform(72, 112)
    neck, lean = ball - rng.uniform(7, 13), rng.uniform(-8, 8)
    dip = rng.uniform(-8, 8, 2)
    around = np.radians(np.linspace(205, -25, 24))
    head = np.c_[mid + lean + ball * np.cos(around), tall - ball + ball * np.sin(around)]
    left = [(0, 0), (0.5 * (mid - neck), dip[0]), (mid - neck, 0)]
    right = [(mid + neck, 0), (length - 0.5 * (length - mid - neck), dip[1]), (length, 0)]
    path = resample(np.concatenate([left, head, right]), 400)
    # soften the joins; extending each end by its mirror image keeps the ends in place
    longer = np.r_[2 * path[0] - path[40:0:-1], path, 2 * path[-1] - path[-2:-42:-1]]
    curve = resample(gaussian_filter1d(longer, 7, axis=0)[40:-40], 240)
    return start + curve[:, :1] * along + curve[:, 1:] * away


def _wobble(n, size, rng):
    """Smooth random error, as left by a slightly wrong outline."""
    t = np.arange(n) / n * 2 * np.pi
    total = np.zeros((n, 2))
    for k in range(3, 30):
        total += rng.normal(size=2) * np.cos(k * t)[:, None] + rng.normal(size=2) * np.sin(k * t)[:, None]
    return total * size / np.sqrt(27)


def make_puzzle(rows, cols, seed=0, noise=0.4, side=290.0, settings=Settings()):
    """(pieces, edges, truth) with pieces shuffled and turned to random angles.

    truth maps each piece's name to its (row, col).
    """
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(np.arange(cols + 1.0), np.arange(rows + 1.0)), -1) * side
    shift = rng.uniform(-22, 22, grid.shape)
    shift[[0, -1], :, 1] = 0
    shift[:, [0, -1], 0] = 0
    grid += shift

    def cut(a, b, border):
        return resample(np.array([a, b]), 240) if border else _knob(a, b, rng)

    across = [[cut(grid[r, c], grid[r, c + 1], r in (0, rows)) for c in range(cols)] for r in range(rows + 1)]
    down = [[cut(grid[r, c], grid[r + 1, c], c in (0, cols)) for c in range(cols + 1)] for r in range(rows)]

    pieces, truth = [], {}
    for name, cell in enumerate(rng.permutation(rows * cols)):
        r, c = divmod(int(cell), cols)
        loop = [across[r][c], down[r][c + 1], across[r + 1][c][::-1], down[r][c][::-1]]
        outline = np.concatenate([part[:-1] for part in loop])
        angle = rng.uniform(0, 2 * np.pi)
        spin = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        outline = np.roll(outline, rng.integers(len(outline)), axis=0) @ spin.T
        outline = outline + _wobble(len(outline), noise, rng)
        pieces.append(make_piece(str(name), tidy(outline, settings), settings))
        truth[name] = (r, c)
    return pieces, make_edges(pieces, settings), truth


def share_correct(solution, truth):
    """Share of true joints between neighbours that the solution contains."""
    where = {spot: p for p, spot in truth.items()}
    want = set()
    for (r, c), p in where.items():
        for near in ((r + 1, c), (r, c + 1)):
            if near in where:
                want.add(frozenset((p, where[near])))
    got = {frozenset((a // 4, b // 4)) for a, b, _ in solution.joints}
    return len(got & want) / len(want)
