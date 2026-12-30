"""Stage 6c on the CPU: the same search as in beam.cu, one partial grid after the other.

Scoring joints takes far longer here than the search itself. So a joint is only scored when
the partial grid that needs it could still end up among the cheapest.
"""

from collections import namedtuple

import numpy as np
from numba import njit

from ..board import border_at, borders
from .matching import edge_table, place

# Partial grids, one row each. `key` stands for the pieces used and the open edges, `below` has
# the edge open under each column and `right` the one beside the last cell, or -1. `used` has
# one bit per piece.
States = namedtuple("States", "cost key holes right below used")
# Ways to fill the next cell. `up` is the edge that faces up, or -1 for a hole. `ask` has the
# table positions of the joints above and to the left if they are not scored yet, else -1.
Found = namedtuple("Found", "cost key state up ask")


@njit
def _side(up, d):
    """The edge that faces direction d when edge `up` faces up."""
    return (up & ~3) | ((up + d) & 3)


@njit
def _is_used(states, s, up):
    return states.used[s, up >> 5] >> (up >> 2 & 7) & 1


@njit
def _scramble(x):
    x = (x ^ x >> np.uint64(30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ x >> np.uint64(27)) * np.uint64(0x94D049BB133111EB)
    return x ^ x >> np.uint64(31)


@njit
def _piece_key(p):
    return _scramble(np.uint64(0x9E3779B97F4A7C15) * np.uint64(p + 1))


@njit
def _edge_key(column, edge):
    return _scramble(np.uint64(0xD1342543DE82EF95) * np.uint64((column + 1) << 32 | (edge + 2)))


@njit
def _file(found, i, slots, mask):
    """Puts a way to fill the cell in the hash table, unless a cheaper twin is there already."""
    h = np.int64(found.key[i] & np.uint64(mask))
    while slots[h] >= 0 and found.key[slots[h]] != found.key[i]:
        h = (h + 1) & mask
    if slots[h] < 0 or found.cost[i] < found.cost[slots[h]]:
        slots[h] = i


@njit
def _limit(found, slots, width):
    """The highest cost that still belongs to the cheapest `width`."""
    costs, count = np.empty(len(slots)), 0
    for i in slots:
        if i >= 0:
            costs[count] = found.cost[i]
            count += 1
    if count <= width:
        return np.inf
    # quickselect: sort only the part that has the place we want
    low, high = 0, count - 1
    while low < high:
        middle, i, j = costs[(low + high) // 2], low, high
        while i <= j:
            while costs[i] < middle:
                i += 1
            while costs[j] > middle:
                j -= 1
            if i <= j:
                costs[i], costs[j] = costs[j], costs[i]
                i, j = i + 1, j - 1
        if width - 1 <= j:
            high = j
        elif width - 1 >= i:
            low = i
        else:
            break
    return costs[width - 1]


@njit(nogil=True, cache=True)
def _extend(edge, flat, near, fits, cost, states, count, r, c, border, missing, poor, width, found, slots):
    """Lists all ways to fill the next cell.

    Returns (how many, how much of the hash table is in use, table positions to score).
    """
    n, most = 0, len(found.cost)
    for s in range(count):
        above = states.below[s, c] if r else np.int32(-1)
        left = states.right[s] if c else np.int32(-1)
        free = above < 0 and left < 0
        old = states.key[s] ^ _edge_key(c, states.below[s, c])
        choices = len(fits) if free else 2 * near.shape[1]
        # -1 stands for leaving the cell empty
        for i in range(-1 if states.holes[s] < missing else 0, choices):
            if n == most:
                break
            up, add = -1, poor
            found.ask[n, 0] = found.ask[n, 1] = -1
            if i >= 0 and free:  # any piece with the right border fits
                up, add = fits[i], 0.0
                if _is_used(states, s, up):
                    continue
            elif i >= 0:
                beside, k = (above, i) if i < near.shape[1] else (left, i - near.shape[1])
                partner = near[beside, k] if beside >= 0 else -1
                if partner < 0:
                    continue
                up = partner if i < near.shape[1] else _side(partner, 1)
                if flat[up] != border or _is_used(states, s, up):
                    continue
                add = 0.0
                for way in range(2):
                    beside, mine = (above, up) if way == 0 else (left, _side(up, 3))
                    if beside >= 0:
                        at = place(edge, beside, mine)
                        if at < 0:
                            add = np.inf
                        elif cost[at] != cost[at]:
                            found.ask[n, way] = at
                        else:
                            add += cost[at]
                if add > 2 * poor:
                    continue
            found.cost[n], found.state[n], found.up[n] = states.cost[s] + add, s, up
            found.key[n] = old ^ _edge_key(c, _side(up, 2) if up >= 0 else -1)
            if up >= 0:
                found.key[n] ^= _piece_key(up // 4)
            n += 1

    size = 2
    while size < 2 * n:
        size *= 2
    slots[:size] = -1
    for i in range(n):
        if found.ask[i, 0] < 0 and found.ask[i, 1] < 0:
            _file(found, i, slots, size - 1)
    limit = _limit(found, slots[:size], width)
    ask, asked = np.empty(2 * n, np.int64), 0
    for i in range(n):
        for at in found.ask[i]:
            if at >= 0 and found.cost[i] >= limit:
                found.cost[i] = np.inf
            elif at >= 0 and cost[at] != cost[at]:
                cost[at] = -1  # so that it is not listed twice
                ask[asked] = at
                asked += 1
    return n, size, ask[:asked]


@njit(nogil=True, cache=True)
def _keep(cost, states, after, c, poor, width, found, n, slots, parent, trail):
    """Turns the cheapest ways to fill the cell into the next states. Returns how many."""
    for i in range(n):
        if (found.ask[i, 0] >= 0 or found.ask[i, 1] >= 0) and found.cost[i] < np.inf:
            for at in found.ask[i]:
                if at >= 0:
                    found.cost[i] += cost[at]
            if found.cost[i] - states.cost[found.state[i]] <= 2 * poor:
                _file(found, i, slots, len(slots) - 1)
    limit, count = _limit(found, slots, width), 0
    for i in slots:
        if i >= 0 and found.cost[i] <= limit and count < width:
            s, up = found.state[i], found.up[i]
            after.cost[count], after.key[count] = found.cost[i], found.key[i]
            after.holes[count] = states.holes[s] + (up < 0)
            after.below[count], after.used[count] = states.below[s], states.used[s]
            after.right[count] = _side(up, 1) if up >= 0 else -1
            after.below[count, c] = _side(up, 2) if up >= 0 else -1
            if up >= 0:
                after.used[count, up >> 5] |= 1 << (up >> 2 & 7)
            parent[count], trail[count] = s, up
            count += 1
    return count


def beam(graph, rows, cols, missing, width):
    """The edge that faces up in each cell, row by row, or -1 for a hole. See assemble.beam."""
    flat, fits, start = borders(graph.edges.kind)
    edge, near = edge_table(graph), graph.near
    most = max(width * (2 * near.shape[1] + 1), len(fits))
    found = Found(
        np.empty(most), np.empty(most, np.uint64), np.empty(most, np.int32), np.empty(most, np.int32),
        np.empty((most, 2), np.int64),
    )  # fmt: skip
    slots = np.empty(2 ** (int(np.log2(most)) + 2), np.int64)
    states, after = (
        States(
            np.zeros(width), np.zeros(width, np.uint64), np.zeros(width, np.int32), np.full(width, -1, np.int32),
            np.full((width, cols), -1, np.int32), np.zeros((width, len(edge) // 32 + 1), np.uint8),
        )
        for _ in range(2)
    )  # fmt: skip
    parent, trail = np.empty((2, rows * cols, width), np.int32)
    count, best, filled = 1, 0, 0
    for step in range(rows * cols):
        r, c = divmod(step, cols)
        border = border_at(r, c, rows, cols)
        n, size, ask = _extend(
            edge, flat, near, fits[start[border] : start[border + 1]], graph.cost, states, count, r, c, border,
            missing, graph.poor, width, found, slots,
        )  # fmt: skip
        if len(ask):
            graph.scores.score(ask)
        count = _keep(graph.cost, states, after, c, graph.poor, width, found, n, slots[:size], parent[step], trail[step])
        if not count:
            break
        states, after = after, states
        best, filled = int(states.cost[:count].argmin()), step + 1
    ups = []
    for step in reversed(range(filled)):
        ups.append(int(trail[step, best]))
        best = parent[step, best]
    return ups[::-1]
