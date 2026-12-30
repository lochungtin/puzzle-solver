"""Compiled inner loops for matching edge curves.

Every curve passed in is centred on its own mean and has the same number of points,
with sockets reversed, so point i of a stud belongs near point i of its socket.
"""

import numpy as np
from numba import njit, prange

BIG = 1e18


@njit(cache=True, fastmath=True)
def _turn(p, q):
    """Cosine and sine of the rotation that best lays p over q."""
    c = 0.0
    s = 0.0
    for i in range(len(p)):
        c += p[i, 0] * q[i, 0] + p[i, 1] * q[i, 1]
        s += p[i, 0] * q[i, 1] - p[i, 1] * q[i, 0]
    h = np.sqrt(c * c + s * s) + 1e-12
    return c / h, s / h


@njit(cache=True, fastmath=True)
def _rotate(p, c, s, out):
    for i in range(len(p)):
        x = p[i, 0]
        y = p[i, 1]
        out[i, 0] = c * x - s * y
        out[i, 1] = s * x + c * y


# ---------------------------------------------------------------- closest point


@njit(cache=True, fastmath=True)
def _closest(a, q, window, hit):
    """Mean squared distance from points a to path q; hit gets the closest places."""
    total = 0.0
    n = len(q)
    for i in range(len(a)):
        best = BIG
        for j in range(max(0, i - window), min(n - 1, i + window)):
            dx = q[j + 1, 0] - q[j, 0]
            dy = q[j + 1, 1] - q[j, 1]
            t = ((a[i, 0] - q[j, 0]) * dx + (a[i, 1] - q[j, 1]) * dy) / (dx * dx + dy * dy + 1e-12)
            t = min(1.0, max(0.0, t))
            x = q[j, 0] + t * dx
            y = q[j, 1] + t * dy
            d = (a[i, 0] - x) ** 2 + (a[i, 1] - y) ** 2
            if d < best:
                best = d
                hit[i, 0] = x
                hit[i, 1] = y
        total += best
    return total / len(a)


@njit(cache=True, fastmath=True)
def _refit(a, to_q, q, to_a):
    """Move a so that a meets to_q and to_a meets q, as closely as possible."""
    n = len(a)
    sx = sy = tx = ty = 0.0
    for i in range(n):
        sx += a[i, 0] + to_a[i, 0]
        sy += a[i, 1] + to_a[i, 1]
        tx += to_q[i, 0] + q[i, 0]
        ty += to_q[i, 1] + q[i, 1]
    sx /= 2 * n
    sy /= 2 * n
    tx /= 2 * n
    ty /= 2 * n
    c = 0.0
    s = 0.0
    for i in range(n):
        x = a[i, 0] - sx
        y = a[i, 1] - sy
        u = to_q[i, 0] - tx
        v = to_q[i, 1] - ty
        c += x * u + y * v
        s += x * v - y * u
        x = to_a[i, 0] - sx
        y = to_a[i, 1] - sy
        u = q[i, 0] - tx
        v = q[i, 1] - ty
        c += x * u + y * v
        s += x * v - y * u
    h = np.sqrt(c * c + s * s) + 1e-12
    c /= h
    s /= h
    for i in range(n):
        x = a[i, 0] - sx
        y = a[i, 1] - sy
        a[i, 0] = c * x - s * y + tx
        a[i, 1] = s * x + c * y + ty


@njit(cache=True, fastmath=True)
def closest_point_cost(p, q, rounds, window):
    """RMS gap between two edges once p is laid over q as well as it can be."""
    a = np.empty_like(p)
    c, s = _turn(p, q)
    _rotate(p, c, s, a)
    to_q = np.empty_like(p)
    to_a = np.empty_like(p)
    for _ in range(rounds):
        _closest(a, q, window, to_q)
        _closest(q, a, window, to_a)
        _refit(a, to_q, q, to_a)
    return np.sqrt((_closest(a, q, window, to_q) + _closest(q, a, window, to_a)) / 2)


@njit(cache=True, parallel=True)
def closest_point_costs(curves, first, second, rounds, window):
    out = np.empty(len(first))
    for k in prange(len(first)):
        out[k] = closest_point_cost(curves[first[k]], curves[second[k]], rounds, window)
    return out


# ------------------------------------------------------------------------- DTW


@njit(cache=True, fastmath=True)
def dtw(p, q, band, limit):
    """Banded DTW total (squared distances). Gives up once it must exceed limit."""
    n = len(p)
    prev = np.full(n + 1, BIG)
    row = np.full(n + 1, BIG)
    prev[0] = 0.0
    for i in range(1, n + 1):
        lo = max(1, i - band)
        hi = min(n, i + band)
        row[lo - 1] = BIG
        low = BIG
        for j in range(lo, hi + 1):
            d = (p[i - 1, 0] - q[j - 1, 0]) ** 2 + (p[i - 1, 1] - q[j - 1, 1]) ** 2
            v = d + min(prev[j - 1], prev[j], row[j - 1])
            row[j] = v
            if v < low:
                low = v
        if low > limit:
            return BIG
        if hi < n:
            row[hi + 1] = BIG
        prev, row = row, prev
    return prev[n]


@njit(cache=True, parallel=True)
def envelopes(curves, band):
    """Box around each stretch of curve that DTW may match to a given point."""
    m, n, _ = curves.shape
    out = np.empty((m, n, 4))
    for e in prange(m):
        for i in range(n):
            x0 = y0 = BIG
            x1 = y1 = -BIG
            for j in range(max(0, i - band), min(n, i + band + 1)):
                x0 = min(x0, curves[e, j, 0])
                x1 = max(x1, curves[e, j, 0])
                y0 = min(y0, curves[e, j, 1])
                y1 = max(y1, curves[e, j, 1])
            out[e, i, 0] = x0
            out[e, i, 1] = x1
            out[e, i, 2] = y0
            out[e, i, 3] = y1
    return out


@njit(cache=True, fastmath=True)
def _bound(p, c, s, box):
    """A total that DTW can never beat (LB_Keogh, in two dimensions)."""
    total = 0.0
    for i in range(len(p)):
        x = c * p[i, 0] - s * p[i, 1]
        y = s * p[i, 0] + c * p[i, 1]
        dx = max(0.0, box[i, 0] - x, x - box[i, 1])
        dy = max(0.0, box[i, 2] - y, y - box[i, 3])
        total += dx * dx + dy * dy
    return total


@njit(cache=True, parallel=True)
def dtw_nearest(curves, boxes, mine, others, start, stop, band, keep, prune):
    """The `keep` best partners by DTW for each edge in `mine`.

    others[start[k]:stop[k]] are the candidates for mine[k]. Candidates are visited
    from the lowest bound up, so the search ends as soon as no later one can win.
    Returns (partners, totals, full DTW runs); unused slots hold -1.
    """
    who = np.full((len(mine), keep), -1, np.int64)
    val = np.full((len(mine), keep), BIG)
    runs = np.zeros(len(mine), np.int64)
    for k in prange(len(mine)):
        p = curves[mine[k]]
        cand = others[start[k] : stop[k]]
        m = len(cand)
        cs = np.empty(m)
        sn = np.empty(m)
        bound = np.zeros(m)
        for a in range(m):
            cs[a], sn[a] = _turn(p, curves[cand[a]])
            if prune:
                bound[a] = _bound(p, cs[a], sn[a], boxes[cand[a]])
        order = np.argsort(bound)
        moved = np.empty_like(p)
        for a in order:
            worst = val[k, keep - 1]
            if prune and bound[a] >= worst:
                break
            _rotate(p, cs[a], sn[a], moved)
            runs[k] += 1
            total = dtw(moved, curves[cand[a]], band, worst if prune else BIG)
            if total < worst:
                slot = keep - 1
                while slot > 0 and val[k, slot - 1] > total:
                    val[k, slot] = val[k, slot - 1]
                    who[k, slot] = who[k, slot - 1]
                    slot -= 1
                val[k, slot] = total
                who[k, slot] = cand[a]
    return who, val, runs
