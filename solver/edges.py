"""Stages 3 and 4: cut each outline into labelled edges and edge curves.

Sides are numbered 0 to 3 clockwise, side 0 facing up once the piece's tilt is
removed. Edge `4 * piece + side` is the id used everywhere else.
"""

from dataclasses import dataclass, field

import numpy as np

from .corners import find_corners, pose
from .outline import resample
from .settings import Settings

FLAT, STUD, SOCKET = 0, 1, 2
KIND_NAMES = ("flat", "stud", "socket")


@dataclass
class Piece:
    name: str
    outline: np.ndarray  # photo pixels, clockwise
    corners: np.ndarray  # corner k starts side k
    sides: list  # outline points of each side, corner to corner
    tilt: float  # degrees; turn by -tilt to square the piece up
    margin: float  # how clearly the corners beat the runner-up


@dataclass
class Edges:
    """One row per edge id."""

    kind: np.ndarray
    length: np.ndarray  # corner to corner
    height: np.ndarray  # furthest distance from the corner-to-corner line
    curve: np.ndarray  # (edges, points, 2); sockets reversed so partners run alike
    centred: np.ndarray = field(init=False)

    def __post_init__(self):
        self.centred = self.curve - self.curve.mean(axis=1, keepdims=True)


def make_piece(name, outline, settings: Settings):
    index, margin = find_corners(outline, settings)
    first, tilt = pose(outline[index])
    index = np.roll(index, -first)
    n = len(outline)
    sides = []
    for a, b in zip(index, np.roll(index, -1)):
        sides.append(outline[np.arange(a, b + 1 if b > a else b + n + 1) % n])
    return Piece(name, outline, outline[index], sides, tilt, margin)


def make_edges(pieces, settings: Settings):
    kinds, lengths, heights, curves = [], [], [], []
    for piece in pieces:
        for side in piece.sides:
            chord = side[-1] - side[0]
            length = float(np.hypot(*chord))
            away = ((side - side[0]) @ np.array([chord[1], -chord[0]])) / length
            height = float(away[np.abs(away).argmax()])
            if abs(height) < settings.flat_limit:
                kind = FLAT
            else:
                kind = STUD if height > 0 else SOCKET
            curve = resample(side, settings.curve_points)
            kinds.append(kind)
            lengths.append(length)
            heights.append(abs(height))
            curves.append(curve[::-1] if kind == SOCKET else curve)
    return Edges(np.array(kinds), np.array(lengths), np.array(heights), np.array(curves))


def grid_size(n_pieces, n_flat):
    """(rows, cols, missing pieces) with rows <= cols, from the counts alone.

    A complete grid has 2 * (rows + cols) flat edges. If the counts do not fit one,
    the grid needing the fewest missing pieces is used.
    """
    best = None
    for rows in range(1, n_pieces + 1):
        if rows * rows > 4 * n_pieces + 4:
            break
        for cols in range(max(rows, -(-n_pieces // rows)), n_flat // 2 + 3):
            missing = rows * cols - n_pieces
            if best and missing >= best[2]:
                break
            absent = 2 * (rows + cols) - n_flat
            if 0 <= absent <= 2 * missing:
                best = (rows, cols, missing)
    if best is None:
        raise ValueError(f"{n_pieces} pieces with {n_flat} flat edges fit no rectangle")
    return best
