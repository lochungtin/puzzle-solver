"""Stage 2: find the four corners of a piece and how far it is tilted."""

from itertools import combinations

import numpy as np

from .outline import signed_area
from .settings import Settings


def turning(outline, reach):
    """Degrees the outline turns at each point; positive at outward corners."""
    before = outline - np.roll(outline, reach, 0)
    after = np.roll(outline, -reach, 0) - outline
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    return np.degrees(np.arctan2(cross, (before * after).sum(1)))


def _side_penalty(segment):
    """How unlike a flat, stud or socket side this stretch of outline is."""
    chord = segment[-1] - segment[0]
    length = np.hypot(*chord)
    ux, uy = chord / length
    rel = segment - segment[0]
    along = (rel[:, 0] * ux + rel[:, 1] * uy) / length
    away = rel[:, 0] * uy - rel[:, 1] * ux
    shoulder = max(3, int(0.12 * len(segment)))
    penalty = max(np.abs(away[:shoulder]).max(), np.abs(away[-shoulder:]).max()) / 40
    tip = np.abs(away).argmax()
    if abs(away[tip]) > 22:
        penalty += abs(along[tip] - 0.5)
    return penalty


def find_corners(outline, settings: Settings):
    """Returns (four indices in clockwise order, margin over the runner-up).

    A small margin means a clearly different set of corners scored almost as well.
    """
    n = len(outline)
    turn = turning(outline, settings.corner_reach)
    peak = np.max([np.roll(turn, j) for j in range(-12, 13)], axis=0)
    cand = np.where((turn > settings.corner_min_turn) & (turn == peak))[0]
    m = len(cand)
    if m < 4:
        raise ValueError(f"only {m} corner candidates")

    size = np.sqrt(signed_area(outline))
    pts = outline[cand]
    vec = pts[None] - pts[:, None]  # vec[i, j] runs from i to j
    dist = np.hypot(vec[..., 0], vec[..., 1])
    allowed = (dist > 0.65 * size) & (dist < 1.5 * size)
    penalty = np.full((m, m), np.inf)
    for i in range(m):
        for j in range(m):
            if i != j and allowed[i, j]:
                stop = cand[j] if j > i else cand[j] + n
                penalty[i, j] = _side_penalty(outline[np.arange(cand[i], stop + 1) % n])

    quads = np.array(list(combinations(range(m), 4)))
    nxt = np.roll(quads, -1, axis=1)
    length = dist[quads, nxt]
    side = penalty[quads, nxt].sum(1)
    ok = np.isfinite(side)
    quads, nxt, length, side = quads[ok], nxt[ok], length[ok], side[ok]
    if not len(quads):
        raise ValueError("no four corners form a piece shape")
    unit = vec[quads, nxt] / length[..., None]
    skew = np.abs((unit * np.roll(unit, -1, axis=1)).sum(2))
    mean = length.mean(1)
    score = (
        skew.sum(1)
        + np.abs(length[:, 0] - length[:, 2]) / mean
        + np.abs(length[:, 1] - length[:, 3]) / mean
        - 0.02 * np.minimum(turn[cand][quads], 90).mean(1)
        + side
        + np.where(skew.max(1) > 0.5, 1e3, 0.0)
    )
    order = np.argsort(score, kind="stable")
    if score[order[0]] > 500:
        raise ValueError("no four corners form a piece shape")
    margin = float(score[order[1]] - score[order[0]]) if len(order) > 1 else np.inf
    return cand[quads[order[0]]], margin


def pose(corners):
    """(first side, tilt) for four corner points in clockwise order.

    Side k runs from corner k to corner k+1. `first` is the side that faces up once
    the piece is turned by -tilt degrees, with tilt within 45 degrees of zero.
    """
    d = np.roll(corners, -1, axis=0) - corners
    angle = np.arctan2(d[:, 1], d[:, 0]) - np.arange(4) * np.pi / 2
    lead = np.degrees(np.angle(np.exp(1j * angle).mean()))
    quarter = int(np.floor(lead / 90 + 0.5))
    return (-quarter) % 4, float(lead - 90 * quarter)
