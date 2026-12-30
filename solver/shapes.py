"""Stages 1 to 4: photos -> outlines -> corners -> labelled edges.

These are compiled loops (Numba), each for one photo, so every CPU core can work on a
photo of its own. The tests check them against OpenCV, scikit-image and NumPy.

Sides are numbered 0 to 3 clockwise, side 0 facing up once the piece's tilt is
removed. Edge `4 * piece + side` is the id used everywhere else.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .cores import on_every_core
from .settings import Settings

FLAT, STUD, SOCKET = 0, 1, 2
KIND_NAMES = ("flat", "stud", "socket")
FAR = 1e18


@dataclass
class Edges:
    """One row per edge id."""

    kind: np.ndarray
    length: np.ndarray  # corner to corner
    height: np.ndarray  # furthest distance from the corner-to-corner line
    curve: np.ndarray  # (edges, points, 2); sockets reversed so partners run alike
    centred: np.ndarray  # the same, with each curve's mean at the origin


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


def read_shapes(batches, settings: Settings, gallery=None) -> Shapes:
    """Shapes of all the photos in (names, images) batches, as made by load.py.

    A gallery, if given, gets to draw each batch before its photos are let go.
    """
    parts = []
    for names, images in batches:
        outlines = on_every_core(lambda image: trace(image, settings.threshold), images)
        parts.append(measure(names, outlines, settings))
        if gallery:
            gallery.add(images, parts[-1])
    return join(parts)


def measure(names, outlines, settings: Settings) -> Shapes:
    """Corners and labelled edges of closed outlines, given as trace() returns them."""
    sigma = settings.outline_smooth
    reach = int(4 * sigma) + 1 if sigma > 0 else 0
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / max(sigma, 1e-9)) ** 2)
    weight /= weight.sum()
    s = settings

    def one(outline):
        return _measure(
            *outline, weight, s.corner_reach, s.corner_min_turn, s.flat_limit, s.outline_points, s.curve_points
        )

    rows = on_every_core(one, outlines)
    _complain(names, [row[0] for row in rows])
    _, outline, corner, tilt, margin, kind, length, height, curve = (np.array(column) for column in zip(*rows))
    curve = curve.reshape(-1, *curve.shape[2:])
    centred = curve - curve.mean(1, keepdims=True)
    edges = Edges(kind.ravel(), length.ravel(), height.ravel(), curve, centred)
    return Shapes(list(names), outline, corner, tilt, np.where(margin < FAR / 2, margin, np.inf), edges)


NO_OUTLINE, CUT_OFF, SEVERAL, NOT_A_PIECE = -1, -2, -3, -10


def _complain(names, states):
    reasons = {
        NO_OUTLINE: "no outline found",
        CUT_OFF: "the piece touches the edge of the image",
        SEVERAL: "more than one large outline",
        NOT_A_PIECE: "no four corners form a piece shape",
    }
    problems = [
        f"{name}: {reasons.get(state) or f'only {-4 - state} corner candidates'}"
        for name, state in zip(names, states)
        if state < 0
    ]
    if problems:
        raise ValueError("could not read some pieces:\n  " + "\n  ".join(problems))


# -------------------------------------------------------------------- outlines

# Marching squares. A cell lies between four pixels, and its case has a bit for each that
# is lighter than the cut: 1 top left, 2 top right, 4 bottom left, 8 bottom right.
# LEAVE[case, side entered] = side left by, or -1. The lighter pixels stay on one side.
TOP, RIGHT, BOTTOM, LEFT = range(4)
LEAVE = np.full((16, 4), -1)
for _case, _enter, _leave in (
    (1, TOP, LEFT), (2, RIGHT, TOP), (3, RIGHT, LEFT), (4, LEFT, BOTTOM), (5, TOP, BOTTOM),
    (6, RIGHT, TOP), (6, LEFT, BOTTOM), (7, RIGHT, BOTTOM), (8, BOTTOM, RIGHT), (9, TOP, LEFT),
    (9, BOTTOM, RIGHT), (10, BOTTOM, TOP), (11, BOTTOM, LEFT), (12, LEFT, RIGHT), (13, TOP, RIGHT),
    (14, LEFT, TOP),
):  # fmt: skip
    LEAVE[_case, _enter] = _leave


@njit(nogil=True, cache=True)
def trace(photo, level):
    """The longest outline in a photo: (points, 0), or (nothing, reason).

    The cut sits just above the background. An automatic cut lands near the grey of
    the piece's side wall and flips between the wall and the top face.
    """
    tall, wide = photo.shape[:2]
    nothing = np.empty((0, 2))
    if tall < 3 or wide < 3:
        return nothing, NO_OUTLINE
    soft = _soften(photo)
    seen = np.zeros((tall, wide), np.uint8)
    # lengths are negative for lines that run off the photo
    longest = second = last = 0
    for r in range(tall - 1):
        for c in range(wide - 1):
            light = soft[r, c] > level
            if light == (soft[r, c + 1] > level) == (soft[r + 1, c] > level) == (soft[r + 1, c + 1] > level):
                continue
            case = _case_of(soft, r, c, level)
            for side in range(4):
                if LEAVE[case, side] >= 0 and not seen[r, c] >> side & 1:
                    length, end = _follow(soft, level, r, c, side, seen, nothing)
                    if abs(length) > abs(longest):
                        longest, second, last = length, longest, end
                    elif abs(length) > abs(second):
                        second = length
    if longest == 0:
        return nothing, NO_OUTLINE
    if longest < 0:
        return nothing, CUT_OFF
    if abs(second) > 0.5 * longest:
        return nothing, SEVERAL
    # start at the last cell in reading order, as scikit-image does
    points, cell = np.empty((longest, 2)), last // 4
    _follow(soft, level, cell // wide, cell % wide, last % 4, seen, points)
    return points, 0


@njit
def _soften(photo):
    """Grey, then a light 3x3 blur, rounded exactly as OpenCV does."""
    tall, wide = photo.shape[:2]
    gray, soft = np.empty((tall, wide), np.uint8), np.empty((tall, wide), np.uint8)
    for r in range(tall):
        for c in range(wide):
            total = np.int32(photo[r, c, 0]) * np.int32(3735) + np.int32(photo[r, c, 1]) * np.int32(19235)
            gray[r, c] = (total + np.int32(photo[r, c, 2]) * np.int32(9798) + np.int32(16384)) >> 15
    # three rows blurred sideways: above, here and below
    rows = np.empty((3, wide), np.uint16)
    _blur_row(gray[1], rows[0])  # beyond the edge, the photo carries on mirrored
    _blur_row(gray[0], rows[1])
    for r in range(tall):
        above, here, below = rows[r % 3], rows[(r + 1) % 3], rows[(r + 2) % 3]
        _blur_row(gray[r + 1 if r + 1 < tall else tall - 2], below)
        for c in range(wide):
            total = np.uint16(above[c]) + np.uint16(2) * np.uint16(here[c]) + np.uint16(below[c])
            soft[r, c] = (total + np.uint16(8)) >> 4
    return soft


@njit
def _blur_row(row, out):
    last = len(row) - 1
    for c in range(1, last):
        out[c] = np.uint16(row[c - 1]) + np.uint16(2) * np.uint16(row[c]) + np.uint16(row[c + 1])
    out[0] = 2 * (np.uint16(row[0]) + np.uint16(row[1]))
    out[last] = 2 * (np.uint16(row[last]) + np.uint16(row[last - 1]))


@njit
def _case_of(soft, r, c, level):
    light = 1 * (soft[r, c] > level) + 2 * (soft[r, c + 1] > level)
    return light + 4 * (soft[r + 1, c] > level) + 8 * (soft[r + 1, c + 1] > level)


@njit
def _share(a, b, level):
    """How far along from a pixel of grey a to one of grey b the cut lies."""
    return 0.0 if a == b else (level - a) / (b - a)


@njit
def _follow(soft, level, r, c, side, seen, points):
    """Walk along a line from one cell. Returns the number of steps, negative if it runs
    off the photo, and the last cell in reading order, as 4 * cell + side entered.
    The places are stored in `points`, unless that is empty."""
    tall, wide = soft.shape
    start, steps, last = (r, c, side), 0, 0
    while True:
        seen[r, c] |= 1 << side
        last = max(last, 4 * (r * wide + c) + side)
        side = LEAVE[_case_of(soft, r, c, level), side]
        if len(points):
            a, b = float(soft[r, c]), float(soft[r, c + 1])
            d, e = float(soft[r + 1, c]), float(soft[r + 1, c + 1])
            if side == TOP:
                points[steps, 0], points[steps, 1] = c + _share(a, b, level), r
            elif side == BOTTOM:
                points[steps, 0], points[steps, 1] = c + _share(d, e, level), r + 1
            elif side == LEFT:
                points[steps, 0], points[steps, 1] = c, r + _share(a, d, level)
            else:
                points[steps, 0], points[steps, 1] = c + 1, r + _share(b, e, level)
        steps += 1
        if side == TOP:
            r, side = r - 1, BOTTOM
        elif side == BOTTOM:
            r, side = r + 1, TOP
        elif side == LEFT:
            c, side = c - 1, RIGHT
        else:
            c, side = c + 1, LEFT
        if r < 0 or c < 0 or r >= tall - 1 or c >= wide - 1:
            return -steps, last
        if (r, c, side) == start:
            return steps, last


# ----------------------------------------------------------- corners and edges


@njit(nogil=True, cache=True)
def _measure(points, state, weight, reach, min_turn, flat_limit, outline_points, curve_points):
    """(state, outline, corner, tilt, margin, then per side: kind, length, height, curve)"""
    outline, corner, margin, tilt = np.zeros((outline_points, 2)), np.zeros(4, np.int64), 0.0, 0.0
    kind, length, height, curve = np.zeros(4, np.int64), np.zeros(4), np.zeros(4), np.zeros((4, curve_points, 2))
    if state == 0:
        outline = _tidy(points, weight, outline_points)
        corner, margin, state = _find_corners(outline, reach, min_turn)
    if state == 0:
        tilt = _square_up(outline, corner)
        for side in range(4):
            path = _between(outline, corner[side], corner[(side + 1) % 4])
            kind[side], length[side], height[side] = _label(path, flat_limit)
            even = _resample(path, curve_points, True)
            curve[side] = even[::-1] if kind[side] == SOCKET else even
    return state, outline, corner, tilt, margin, kind, length, height, curve


@njit(fastmath=True)
def _area(p):
    """Positive when the points run clockwise on screen (y pointing down)."""
    total = 0.0
    for i in range(len(p)):
        j = i + 1 if i + 1 < len(p) else 0
        total += p[i, 0] * p[j, 1] - p[j, 0] * p[i, 1]
    return total / 2


@njit(fastmath=True)
def _resample(path, count, whole):
    """`count` evenly spaced points along a path. `whole` includes its far end."""
    along = np.zeros(len(path))
    for i in range(1, len(path)):
        along[i] = along[i - 1] + np.hypot(path[i, 0] - path[i - 1, 0], path[i, 1] - path[i - 1, 1])
    step, k, out = along[-1] / (count - 1 if whole else count), 0, np.empty((count, 2))
    for i in range(count):
        at = i * step
        while k < len(path) - 2 and along[k + 1] <= at:
            k += 1
        gap = along[k + 1] - along[k]
        part = min(1.0, (at - along[k]) / gap) if gap > 0 else 0.0
        out[i, 0] = path[k, 0] + part * (path[k + 1, 0] - path[k, 0])
        out[i, 1] = path[k, 1] + part * (path[k + 1, 1] - path[k, 1])
    return out


@njit(fastmath=True)
def _tidy(points, weight, count):
    """Any closed outline -> clockwise, evenly spaced, lightly smoothed."""
    size, reach = len(points), len(weight) // 2
    turned = _area(points) < 0
    loop = np.empty((size + 1, 2))
    for i in range(size + 1):
        at = size - 1 - i % size if turned else i % size
        loop[i, 0], loop[i, 1] = points[at, 0], points[at, 1]
    even, out = _resample(loop, count, False), np.zeros((count, 2))
    for i in range(count):
        for k in range(-reach, reach + 1):
            at = (i + k) % count
            out[i, 0] += weight[k + reach] * even[at, 0]
            out[i, 1] += weight[k + reach] * even[at, 1]
    return out


@njit
def _between(outline, a, b):
    """The stretch of outline from point a clockwise to point b."""
    count = (b - a) % len(outline) + 1
    path = np.empty((count, 2))
    for i in range(count):
        path[i] = outline[(a + i) % len(outline)]
    return path


@njit(fastmath=True)
def _side_penalty(path):
    """How unlike a flat, stud or socket side this stretch of outline is."""
    count, shoulder = len(path), max(3, int(0.12 * len(path)))
    ux, uy = path[-1, 0] - path[0, 0], path[-1, 1] - path[0, 1]
    length = np.hypot(ux, uy)
    ux, uy = ux / length, uy / length
    edge = tip = where = 0.0
    for i in range(count):
        x, y = path[i, 0] - path[0, 0], path[i, 1] - path[0, 1]
        away = abs(x * uy - y * ux)
        if i < shoulder or i >= count - shoulder:
            edge = max(edge, away)
        if away > tip:
            tip, where = away, (x * ux + y * uy) / length
    return edge / 40 + (abs(where - 0.5) if tip > 22 else 0.0)


@njit(fastmath=True)
def _find_corners(outline, reach, min_turn):
    """(four points in clockwise order, margin over the runner-up, state)

    A small margin means a clearly different set of corners scored almost as well.
    """
    n, found = len(outline), np.zeros(4, np.int64)
    turn = np.empty(n)  # degrees the outline turns at each point, positive at outward corners
    for i in range(n):
        a, b = outline[(i - reach) % n], outline[(i + reach) % n]
        ax, ay, bx, by = outline[i, 0] - a[0], outline[i, 1] - a[1], b[0] - outline[i, 0], b[1] - outline[i, 1]
        turn[i] = np.degrees(np.arctan2(ax * by - ay * bx, ax * bx + ay * by))
    peaks = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        if turn[i] > min_turn:
            highest = True
            for k in range(-12, 13):
                highest &= turn[i] >= turn[(i + k) % n]
            if highest:
                peaks[m] = i
                m += 1
    if m < 4:
        return found, 0.0, -4 - m

    size = np.sqrt(_area(outline))
    dx, dy, dist, penalty = np.zeros((m, m)), np.zeros((m, m)), np.ones((m, m)), np.full((m, m), FAR)
    for i in range(m):
        for j in range(m):
            if i != j:
                dx[i, j] = outline[peaks[j], 0] - outline[peaks[i], 0]
                dy[i, j] = outline[peaks[j], 1] - outline[peaks[i], 1]
                dist[i, j] = np.hypot(dx[i, j], dy[i, j])
                if 0.65 * size < dist[i, j] < 1.5 * size:
                    penalty[i, j] = _side_penalty(_between(outline, peaks[i], peaks[j]))

    best = second = FAR
    q, ux, uy, long = np.empty(4, np.int64), np.empty(4), np.empty(4), np.empty(4)
    for a in range(m - 3):
        for b in range(a + 1, m - 2):
            for c in range(b + 1, m - 1):
                if penalty[a, b] + penalty[b, c] >= FAR:
                    continue
                for d in range(c + 1, m):
                    sides = penalty[a, b] + penalty[b, c] + penalty[c, d] + penalty[d, a]
                    if sides >= FAR:
                        continue
                    q[0], q[1], q[2], q[3] = a, b, c, d
                    sharp = mean = skew = worst = 0.0
                    for k in range(4):
                        i, j = q[k], q[(k + 1) % 4]
                        long[k] = dist[i, j]
                        ux[k], uy[k] = dx[i, j] / long[k], dy[i, j] / long[k]
                        sharp += min(turn[peaks[i]], 90.0) / 4
                        mean += long[k] / 4
                    for k in range(4):
                        lean = abs(ux[k] * ux[(k + 1) % 4] + uy[k] * uy[(k + 1) % 4])
                        skew, worst = skew + lean, max(worst, lean)
                    uneven = (abs(long[0] - long[2]) + abs(long[1] - long[3])) / mean
                    score = skew + uneven - 0.02 * sharp + sides + (1e3 if worst > 0.5 else 0.0)
                    if score < best:
                        best, second = score, best
                        for k in range(4):
                            found[k] = peaks[q[k]]
                    elif score < second:
                        second = score
    return found, second - best, 0 if best < 500 else NOT_A_PIECE


@njit
def _square_up(outline, corner):
    """Reorder the corners so that side 0 faces up once the piece is turned by minus its
    tilt, which is within 45 degrees of zero. Returns the tilt."""
    x = y = 0.0
    for k in range(4):
        a, b = outline[corner[k]], outline[corner[(k + 1) % 4]]
        angle = np.arctan2(b[1] - a[1], b[0] - a[0]) - k * np.pi / 2
        x, y = x + np.cos(angle), y + np.sin(angle)
    lead = np.degrees(np.arctan2(y, x))
    quarter = int(np.floor(lead / 90 + 0.5))
    old = corner.copy()
    for k in range(4):
        corner[k] = old[(k - quarter) % 4]
    return lead - 90 * quarter


@njit
def _label(path, flat_limit):
    """(kind, corner-to-corner length, height) of a side."""
    ux, uy = path[-1, 0] - path[0, 0], path[-1, 1] - path[0, 1]
    length, height = np.hypot(ux, uy), 0.0
    for i in range(len(path)):
        away = ((path[i, 0] - path[0, 0]) * uy - (path[i, 1] - path[0, 1]) * ux) / length
        if abs(away) > abs(height):
            height = away
    kind = FLAT if abs(height) < flat_limit else STUD if height > 0 else SOCKET
    return kind, length, abs(height)
