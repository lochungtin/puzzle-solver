"""Stages 1 to 4: photos -> outlines -> corners -> labelled edges.

An engine does the work, on the GPU or on the CPU. Either way the results are plain NumPy
arrays, collected here.

Sides are numbered 0 to 3 clockwise, side 0 facing up once the piece's tilt is
removed. Edge `4 * piece + side` is the id used everywhere else.
"""

from dataclasses import dataclass

import numpy as np

from .settings import Settings

FLAT, STUD, SOCKET = 0, 1, 2
KIND_NAMES = ("flat", "stud", "socket")


@dataclass
class Edges:
    """One row per edge id."""

    kind: np.ndarray
    length: np.ndarray  # corner to corner
    height: np.ndarray  # furthest distance from the corner-to-corner line
    curve: np.ndarray  # (edges, points, 2); sockets reversed so partners run alike

    @property
    def centred(self):
        """The curves, each with its mean at the origin."""
        return self.curve - self.curve.mean(1, keepdims=True)


@dataclass
class Shapes:
    """One row per piece."""

    names: list
    outline: np.ndarray  # (pieces, points, 2) in photo pixels, clockwise
    corner: np.ndarray  # (pieces, 4): the outline point where each side starts
    tilt: np.ndarray  # degrees; turn by -tilt to square the piece up
    margin: np.ndarray  # how clearly the corners beat the runner-up
    edges: Edges

    def __len__(self):
        return len(self.names)

    @property
    def middle(self):
        """(pieces, 2): the middle of the four corners, in photo pixels."""
        return self.outline[np.arange(len(self))[:, None], self.corner].mean(1)

    def without(self, *pieces):
        """A copy with some pieces left out."""
        stay = np.setdiff1d(np.arange(len(self)), pieces)
        return join([self], stay)


def join(parts, stay=slice(None)):
    """Combine batches of pieces, optionally keeping only some of the rows."""

    def gather(get, per_piece=1):
        table = np.concatenate([get(part) for part in parts])
        table = table.reshape(-1, per_piece, *table.shape[1:])[stay]
        return table.reshape(-1, *table.shape[2:])

    names = np.array([name for part in parts for name in part.names])[stay].tolist()
    edges = Edges(*(gather(lambda p, f=f: getattr(p.edges, f), 4) for f in Edges.__dataclass_fields__))
    return Shapes(names, *(gather(lambda p, f=f: getattr(p, f)) for f in ("outline", "corner", "tilt", "margin")), edges)


def read_shapes(batches, settings: Settings, engine, gallery=None) -> Shapes:
    """Shapes of all the photos in (names, images) batches, as made by load.py.

    A gallery, if given, gets to draw each batch before its photos are let go.
    """
    parts = []
    for names, images in batches:
        photos, outlines = engine.trace(images, settings)
        parts.append(engine.measure(names, outlines, settings))
        if gallery:
            gallery.add(photos, parts[-1])
    return join(parts)


# What an engine may find wrong with a photo. From -4 down to -7: only 0 to 3 corners.
NO_OUTLINE, CUT_OFF, SEVERAL, TOO_FEW_CORNERS, NOT_A_PIECE = -1, -2, -3, -4, -10


class Unreadable(ValueError):
    """Some photos do not show a piece properly. `problems` is {name: what is wrong}."""

    def __init__(self, problems):
        lines = [f"{name}: {reason}" for name, reason in problems.items()]
        super().__init__("could not read some pieces:\n  " + "\n  ".join(lines))
        self.problems = problems


def complain(names, states):
    """Raise an error that names every piece with a state below 0."""
    reasons = {
        NO_OUTLINE: "no outline found",
        CUT_OFF: "the piece touches the edge of the image",
        SEVERAL: "more than one large outline",
        NOT_A_PIECE: "no four corners form a piece shape",
    }
    problems = {
        name: reasons.get(state) or f"only {TOO_FEW_CORNERS - state} corner candidates"
        for name, state in zip(names, states)
        if state < 0
    }
    if problems:
        raise Unreadable(problems)
