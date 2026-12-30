"""Stage 5 on the CPU: fills in the cost table of a MatchGraph.

The innermost loops are laid out so that the processor can take 8 numbers at a time. The
compiler only does that for loops over few arrays, because it has to rule out that they
overlap. That is why these loops are small functions of their own.

Numba keeps compiled code on disk. beam.py and repair.py have code from this file compiled
into theirs, so after a change here, delete the __pycache__ folders.
"""

from collections import namedtuple

import numpy as np
from numba import njit

from ..shapes import SOCKET, STUD
from .cores import in_parts

FAR = np.float32(1e30)

# ------------------------------------------------------------------ the table

# What compiled code needs to find a joint in the cost table, as a table with a row per edge.
# The last three columns are only filled in for studs.
KIND, RANK, FIRST, STOP, OFFSET = range(5)


def edge_table(graph):
    edge = np.zeros((len(graph.kind), 5), np.int64)
    edge[:, KIND], edge[:, RANK] = graph.kind, graph.rank
    edge[graph.studs, FIRST:] = np.c_[graph.first, graph.stop, graph.offset[:-1]]
    return edge


@njit(forceinline=True)
def place(edge, a, b):
    """The table position of a joint, or -1 if the two edges cannot meet."""
    if edge[a, KIND] == SOCKET:
        a, b = b, a
    if edge[a, KIND] != STUD or edge[b, KIND] != SOCKET or a // 4 == b // 4:
        return -1
    k = edge[b, RANK]
    if k < edge[a, FIRST] or k >= edge[a, STOP]:
        return -1
    return edge[a, OFFSET] + k - edge[a, FIRST]


# -------------------------------------------------------------- closest point

# Rows of a path: the points of a curve, the steps from each to the next, and 1 / length^2 of
# the steps. Both ends are padded with points too far away to be the closest.
X, Y, DX, DY, INVERSE = range(5)


def paths(curves, window):
    """Curves as paths."""
    many, n, _ = curves.shape
    path = np.zeros((many, 5, n + 2 * window), np.float32)
    path[:, X:DX] = 1e6
    path[:, X:DX, window : window + n] = curves.transpose(0, 2, 1)
    step = np.diff(curves, axis=1).transpose(0, 2, 1)
    path[:, DX:INVERSE, window : window + n - 1] = step
    path[:, INVERSE, window : window + n - 1] = 1 / ((step**2).sum(1) + 1e-12)
    return path


# The paths of all studs and sockets, and two numbers from the settings.
Fit = namedtuple("Fit", "studs sockets rounds window")


def fit_data(graph):
    s, centred = graph.settings, graph.edges.centred
    studs, sockets = (paths(centred[edges], s.icp_window) for edges in (graph.studs, graph.sockets))
    return Fit(studs, sockets, s.icp_rounds, s.icp_window)


@njit(fastmath=True, error_model="numpy")
def _distances(x, y, px, py, dx, dy, inverse, away):
    """Squared distance from every point to one segment each."""
    for i in range(len(x)):
        hx, hy = x[i] - px[i], y[i] - py[i]
        t = min(np.float32(1), max(np.float32(0), (hx * dx[i] + hy * dy[i]) * inverse[i]))
        ox, oy = hx - t * dx[i], hy - t * dy[i]
        away[i] = ox * ox + oy * oy


@njit(fastmath=True, error_model="numpy")
def _keep_closer(away, now, best, which):
    for i in range(len(away)):
        closer = away[i] < best[i]
        best[i] = away[i] if closer else best[i]
        which[i] = now if closer else which[i]


@njit(fastmath=True, error_model="numpy")
def _to_path(x, y, path, window, gap_x, gap_y, scratch):
    """The gap from each point to the closest place on the path, looking at the 2 * window
    segments around the point with the same number."""
    n = len(x)
    away, best, which = scratch[0], scratch[1], scratch[2]
    best[:], which[:] = FAR, 0
    for j in range(2 * window):
        to = j + n
        _distances(
            x, y, path[X, j:to], path[Y, j:to], path[DX, j:to], path[DY, j:to], path[INVERSE, j:to], away
        )
        _keep_closer(away, np.float32(j), best, which)
    for i in range(n):
        k = i + int(which[i])
        dx, dy = path[DX, k], path[DY, k]
        hx, hy = x[i] - path[X, k], y[i] - path[Y, k]
        t = min(np.float32(1), max(np.float32(0), (hx * dx + hy * dy) * path[INVERSE, k]))
        gap_x[i], gap_y[i] = hx - t * dx, hy - t * dy


@njit(nogil=True, cache=True, fastmath=True, error_model="numpy")
def closest_point(fit, stud, socket):
    """RMS gap between two edges once one is laid over the other as well as it can be.

    Their paths stay as they are. Only the rotation and shift from stud to socket change.
    """
    p, q, rounds, window = fit.studs[stud], fit.sockets[socket], fit.rounds, fit.window
    n = p.shape[1] - 2 * window
    here = slice(window, window + n)
    x, y, u, v = p[X, here], p[Y, here], q[X, here], q[Y, here]
    space = np.empty((11, n), np.float32)
    ax, ay, bx, by = space[0], space[1], space[2], space[3]
    gax, gay, gbx, gby, scratch = space[4], space[5], space[6], space[7], space[8:]
    # both curves are centred, so the first fit is a rotation only
    c = s = sx = sy = np.float32(0)
    for i in range(n):
        c += x[i] * u[i] + y[i] * v[i]
        s += x[i] * v[i] - y[i] * u[i]
    size = np.sqrt(c * c + s * s) + np.float32(1e-12)
    c, s = c / size, s / size
    for round in range(rounds + 1):
        # the stud moved onto the socket, and the socket moved back onto the stud
        for i in range(n):
            ax[i], ay[i] = c * x[i] - s * y[i] + sx, s * x[i] + c * y[i] + sy
            bx[i], by[i] = c * (u[i] - sx) + s * (v[i] - sy), c * (v[i] - sy) - s * (u[i] - sx)
        _to_path(ax, ay, q, window, gax, gay, scratch)
        _to_path(bx, by, p, window, gbx, gby, scratch)
        if round == rounds:
            break
        # refit: this stud point should meet its closest place, and so should this socket point
        fx = fy = tx = ty = c = s = np.float32(0)
        for i in range(n):
            hx, hy, kx, ky = ax[i] - gax[i], ay[i] - gay[i], bx[i] - gbx[i], by[i] - gby[i]
            fx += x[i] + kx
            fy += y[i] + ky
            tx += hx + u[i]
            ty += hy + v[i]
            c += x[i] * hx + y[i] * hy + kx * u[i] + ky * v[i]
            s += x[i] * hy - y[i] * hx + kx * v[i] - ky * u[i]
        each = np.float32(1 / (2 * n))
        c -= each * (fx * tx + fy * ty)
        s -= each * (fx * ty - fy * tx)
        size = np.sqrt(c * c + s * s) + np.float32(1e-12)
        c, s = c / size, s / size
        sx, sy = each * (tx - c * fx + s * fy), each * (ty - s * fx - c * fy)
    total = np.float32(0)
    for i in range(n):
        total += gax[i] * gax[i] + gay[i] * gay[i] + gbx[i] * gbx[i] + gby[i] * gby[i]
    return np.sqrt(total / (2 * n))


@njit(nogil=True, cache=True)
def _score(at, offset, first, fit, cost):
    for i in range(len(at)):
        stud = np.searchsorted(offset, at[i], "right") - 1
        cost[at[i]] = closest_point(fit, stud, at[i] - offset[stud] + first[stud])


# ----------------------------------------------------------------------- DTW

LANES = 32  # sockets compared with a stud side by side


def _side_by_side(curves):
    """Curves in groups of LANES: (group, point, x or y, lane)."""
    many, n, _ = curves.shape
    groups = np.zeros((-(-many // LANES) * LANES, n, 2), np.float32)
    groups[:many] = curves
    return np.ascontiguousarray(groups.reshape(-1, LANES, n, 2).transpose(0, 2, 3, 1))


@njit(fastmath=True, error_model="numpy")
def _add_fit(x, y, u, v, c, s):
    for k in range(LANES):
        c[k] += x * u[k] + y * v[k]
        s[k] += x * v[k] - y * u[k]


@njit(fastmath=True, error_model="numpy")
def _turn(c, s, x, y, ax, ay):
    for k in range(LANES):
        ax[k], ay[k] = c[k] * x - s[k] * y, s[k] * x + c[k] * y


@njit(fastmath=True, error_model="numpy")
def _step(ax, ay, u, v, before, here, above):
    for k in range(LANES):
        dx, dy = ax[k] - u[k], ay[k] - v[k]
        here[k] = min(before[k], min(here[k], above[k])) + dx * dx + dy * dy


@njit(nogil=True, cache=True, fastmath=True, error_model="numpy")
def _warp(group, stop_group, studs, sockets, offset, first, low, high, band, total):
    """Dynamic time warping (summed squared distance) for every pair of similar length whose
    socket is in one of these groups."""
    n = studs.shape[1]
    space = np.empty((4, LANES), np.float32)
    c, s, ax, ay = space[0], space[1], space[2], space[3]
    # cell[k + 1] is the best total up to stud point i and socket point i + k - band
    cell = np.empty((2 * band + 3, LANES), np.float32)
    for g in range(group, stop_group):
        q, begin, end = sockets[g], g * LANES, (g + 1) * LANES
        for stud in range(len(studs)):
            if high[stud] <= begin or low[stud] >= end:
                continue
            p = studs[stud]
            c[:], s[:] = 0, 0
            for i in range(n):
                _add_fit(p[i, 0], p[i, 1], q[i, 0], q[i, 1], c, s)
            for k in range(LANES):
                size = np.sqrt(c[k] * c[k] + s[k] * s[k]) + np.float32(1e-12)
                c[k], s[k] = c[k] / size, s[k] / size
            cell[:] = FAR
            cell[band + 1] = 0  # the diagonal step into the first pair of points is free
            for i in range(n):
                _turn(c, s, p[i, 0], p[i, 1], ax, ay)
                for k in range(2 * band + 1):
                    j = i + k - band
                    if 0 <= j < n:
                        _step(ax, ay, q[j, 0], q[j, 1], cell[k], cell[k + 1], cell[k + 2])
                    else:
                        cell[k + 1] = FAR
            for k in range(max(low[stud], begin), min(high[stud], end)):
                total[offset[stud] + k - first[stud]] = cell[band + 1, k - begin]


# ------------------------------------------------------------- best partners


@njit(nogil=True, cache=True)
def _nearest(start, stop, cost, offset, first, low, high, by_socket, best, who):
    keep = best.shape[1]
    for row in range(start, stop):
        count = 0
        for j in range(low[row], high[row]):
            c = cost[offset[j] + row - first[j]] if by_socket else cost[offset[row] + j - first[row]]
            if not c < FAR or (count == keep and c >= best[row, keep - 1]):
                continue
            count = min(count + 1, keep)
            i = count - 1
            while i > 0 and best[row, i - 1] > c:
                best[row, i], who[row, i] = best[row, i - 1], who[row, i - 1]
                i -= 1
            best[row, i], who[row, i] = c, j


# --------------------------------------------------------------------- scores


class Scores:
    """Fills in the graph's cost table."""

    def __init__(self, graph):
        self.graph, self.fit = graph, fit_data(graph)
        self.cost, self.close, self.keep = graph.cost, graph.close, graph.settings.keep
        self.first, self.offset = graph.first, graph.offset

    def score(self, at):
        """Work out the costs at some table positions."""
        in_parts(lambda a, b: _score(at[a:b], self.offset, self.first, self.fit, self.cost), len(at), 16)

    def ask(self, s, k):
        """Score stud s with socket k."""
        self.score(np.array([self.offset[s] + k - self.first[s]]))

    def complete(self):
        """Score every pair that has no cost yet."""
        self.score(np.flatnonzero(np.isnan(self.cost)))

    def warp_totals(self):
        """The DTW total of every pair of close length, laid out like the cost table."""
        total = np.full(len(self.cost), np.inf, np.float32)
        centred, band = self.graph.edges.centred, self.graph.settings.dtw_band
        studs, sockets = centred[self.graph.studs], _side_by_side(centred[self.graph.sockets])
        where = self.offset, self.first, *self.close[0]
        in_parts(lambda a, b: _warp(a, b, studs, sockets, *where, band, total), len(sockets), 1)
        return total

    def nearest(self, by_socket, costs=None):
        """(costs, partners) of the best `keep` partners of every stud or socket, going by
        the cost table or by another table laid out like it."""
        costs, runs = self.cost if costs is None else costs, self.close[by_socket]
        rows = len(runs[0])
        best, who = np.full((rows, self.keep), np.inf, np.float32), np.full((rows, self.keep), -1, np.int32)
        where = costs, self.offset, self.first, *runs, bool(by_socket)
        in_parts(lambda a, b: _nearest(a, b, *where, best, who), rows, 64)
        return best, who
