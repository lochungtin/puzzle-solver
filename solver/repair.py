"""Stage 6d: when pieces are left over, find the accepted joints that best explain why, ban
them and assemble again.

One attempt is the growing and filling of assemble.py, written out as compiled code (Numba).
Every set of banned joints is an attempt of its own, so many run side by side, one per CPU
core. The tests check that both versions of an attempt agree to the last joint.

This runs on the CPU with either engine. It is all decisions and look-ups, one after the
other, and a graphics card is no good at that.
"""

from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from numba import njit

from .board import unwatched
from .cpu.cores import on_every_core
from .cpu.matching import KIND, RANK, closest_point, edge_table, fit_data, place
from .match import MatchGraph
from .shapes import FLAT, SOCKET

# Two habits below keep compiling short. Functions are given a few wide tables, not many
# arrays. And variables that are passed on start as np.int64(0), not as 0, because Numba would
# compile an extra version of each function for the constant.

# puzzle.edge is the edge_table of cpu/matching.py, and puzzle.fit its fit_data.
Puzzle = namedtuple("Puzzle", "edge cost fit near near_cost poor rows cols small_leftover")

# grid.piece has a row per piece. Clusters are named after their first piece, and what
# belongs to a cluster is in that piece's row.
ROW, COL, TURN, CLUSTER = range(4)
AFTER = 4  # the next piece of the same cluster, in the order they joined
TAIL, SIZE = 5, 6  # of a cluster: its last piece, and how many it has
LINK = 7  # and the next 3: the edge that each side was joined to, or -1
REACH, REACH_BY, WALL, WALL_BY = 11, 15, 19, 23  # and the next 3: Cluster.reach and Cluster.wall
COLUMNS = 27
# grid.cells is a hash table with rows (cluster and cell, piece). The others are working
# space: grid.move holds pieces about to move as (piece, row, col, turn), and grid.note has
# these rows:
FAR, FAR_BY, NEW_WALL, NEW_WALL_BY, JOINED_REACH, JOINED_WALL, CLASH, REFUSED = range(8)
Grid = namedtuple("Grid", "piece cells move note")

NOWHERE = -(10**9)
DOWN, ACROSS = (-1, 0, 1, 0), (0, 1, 0, -1)  # board.STEP


# ---------------------------------------------------------------------- cells


@njit
def _spin(r, c, k):
    k %= 4
    if k == 0:
        return r, c
    if k == 1:
        return c, -r
    if k == 2:
        return -r, -c
    return -c, r


@njit
def _outward(r, c, d):
    return (-r, c, r, -c)[d]


@njit
def _find(cells, g, r, c):
    """(key, row) of a cluster's cell in the hash table. The row is free if the key is new."""
    key = g << 40 | (r + (1 << 19)) << 20 | (c + (1 << 19))
    mask = len(cells) - 1
    i = int(np.uint64(key) * np.uint64(0x9E3779B97F4A7C15) >> np.uint64(40)) & mask
    while cells[i, 0] != -1 and cells[i, 0] != key:
        i = (i + 1) & mask
    return key, i


@njit
def _at(grid, g, r, c):
    """The piece of cluster g in a cell, or -1."""
    p = grid.cells[_find(grid.cells, g, r, c)[1], 1]
    # nothing is ever removed from the table, so make sure that the piece is still there
    if p >= 0 and grid.piece[p, CLUSTER] == g and grid.piece[p, ROW] == r and grid.piece[p, COL] == c:
        return p
    return -1


@njit
def _put(grid, g, p, r, c, t):
    row = grid.piece[p]
    row[ROW], row[COL], row[TURN], row[CLUSTER] = r, c, t, g
    key, i = _find(grid.cells, g, r, c)
    grid.cells[i, 0], grid.cells[i, 1] = key, p


@njit
def _facing(grid, p, d):
    """The edge of a placed piece that faces direction d."""
    return 4 * p + (d - grid.piece[p, TURN]) % 4


@njit
def _alone(puzzle, grid, p):
    """Make a piece a cluster of its own."""
    row = grid.piece[p]
    row[AFTER], row[TAIL], row[SIZE] = -1, p, 1
    for d in range(4):
        row[LINK + d], row[REACH + d], row[REACH_BY + d], row[WALL_BY + d] = -1, 0, p, p
        row[WALL + d] = 0 if puzzle.edge[4 * p + d, KIND] == FLAT else NOWHERE
    _put(grid, p, p, 0, 0, 0)


@njit
def _new_grid(puzzle):
    n = len(puzzle.edge) // 4
    slots = 64
    while slots < 32 * n:  # a piece moves at most log2(n) times while growing
        slots *= 2
    piece, move, note = np.empty((n, COLUMNS), np.int64), np.empty((n, 4), np.int64), np.empty((8, 4), np.int64)
    grid = Grid(piece, np.full((slots, 2), -1), move, note)
    for p in range(n):
        _alone(puzzle, grid, p)
    return grid


# --------------------------------------------------------------------- joints


@njit
def _banned(bans, a, b):
    """Whether a pair of edges is among the banned rows, either way round."""
    for i in range(len(bans)):
        if (bans[i, 0] == a and bans[i, 1] == b) or (bans[i, 0] == b and bans[i, 1] == a):
            return True
    return False


@njit
def _known(puzzle, bans, a, b):
    """MatchGraph.joint, with infinity for banned joints. NaN if there is no score yet."""
    at = place(puzzle.edge, a, b)
    if at < 0:
        return np.inf
    cost = float(puzzle.cost[at])
    return cost if cost > puzzle.poor or not _banned(bans, a, b) else np.inf


@njit
def _joint(puzzle, bans, a, b):
    """The same, but works out the score if there is none."""
    cost = _known(puzzle, bans, a, b)
    if cost != cost:
        # Another attempt may be scoring the same joint right now, with the same result.
        s, k = (b, a) if puzzle.edge[a, KIND] == SOCKET else (a, b)
        cost = float(closest_point(puzzle.fit, puzzle.edge[s, RANK], puzzle.edge[k, RANK]))
        puzzle.cost[place(puzzle.edge, a, b)] = cost
    return cost


@njit
def _rival(puzzle, bans, edge, partner):
    """The cost of an edge's best joint with anyone but `partner`."""
    for k in range(puzzle.near.shape[1]):
        o = puzzle.near[edge, k]
        if o < 0:
            break
        if o != partner and not _banned(bans, edge, o):
            return puzzle.near_cost[edge, k]
    return puzzle.poor


# ------------------------------------------------------------ joining clusters


@njit
def _border_clash(puzzle, grid, g, move):
    """Whether cluster g and the pieces in `move` disagree about the straight border or the size.

    Returns two pieces that cannot both be right, or (-1, -1). Leaves what `move` reaches in
    grid.note.
    """
    piece, note, edge, count = grid.piece, grid.note, puzzle.edge, len(move)
    for d in range(4):
        note[FAR, d] = note[NEW_WALL, d] = NOWHERE
    for i in range(count):
        p, r, c, t = move[i, 0], move[i, 1], move[i, 2], move[i, 3]
        for d in range(4):
            out = _outward(r, c, d)
            if out > note[FAR, d]:
                note[FAR, d], note[FAR_BY, d] = out, p
            if out > note[NEW_WALL, d] and edge[4 * p + (d - t) % 4, KIND] == FLAT:
                note[NEW_WALL, d], note[NEW_WALL_BY, d] = out, p

    for d in range(4):
        reach, reach_by = piece[g, REACH + d], piece[g, REACH_BY + d]
        old_wall, old_wall_by = piece[g, WALL + d], piece[g, WALL_BY + d]
        wall, wall_by = note[NEW_WALL, d], note[NEW_WALL_BY, d]
        if wall != NOWHERE and old_wall != NOWHERE and wall != old_wall:
            return wall_by, old_wall_by
        line = wall if wall != NOWHERE else old_wall
        note[JOINED_REACH, d], note[JOINED_WALL, d] = max(note[FAR, d], reach), line
        if line == NOWHERE:
            continue
        if note[JOINED_REACH, d] > line:
            # something sticks out past the straight border
            if wall != NOWHERE and reach > line:
                return wall_by, reach_by
            return note[FAR_BY, d], wall_by if wall != NOWHERE else old_wall_by
        for i in range(count):
            p, t = move[i, 0], move[i, 3]
            if _outward(move[i, 1], move[i, 2], d) == line and edge[4 * p + (d - t) % 4, KIND] != FLAT:
                return p, old_wall_by if old_wall != NOWHERE else reach_by
        p = g if old_wall == NOWHERE else -1
        while p >= 0:
            if _outward(piece[p, ROW], piece[p, COL], d) == line and edge[_facing(grid, p, d), KIND] != FLAT:
                return wall_by, p
            p = piece[p, AFTER]

    high = note[JOINED_REACH, 0] + note[JOINED_REACH, 2] + 1
    wide = note[JOINED_REACH, 1] + note[JOINED_REACH, 3] + 1
    both_h = note[JOINED_WALL, 0] != NOWHERE and note[JOINED_WALL, 2] != NOWHERE
    both_w = note[JOINED_WALL, 1] != NOWHERE and note[JOINED_WALL, 3] != NOWHERE
    for full_h, full_w in ((puzzle.rows, puzzle.cols), (puzzle.cols, puzzle.rows)):
        if high <= full_h and wide <= full_w and (high == full_h) == both_h and (wide == full_w) == both_w:
            return -1, -1
    far = 0
    for d in range(1, 4):
        if note[FAR, d] - piece[g, REACH + d] > note[FAR, far] - piece[g, REACH + far]:
            far = d
    return note[FAR_BY, far], piece[g, REACH_BY + (far + 2) % 4]


@njit
def _check(puzzle, bans, grid, g, move):
    """Board.check for adding pieces to cluster g, given as rows of grid.move.

    Returns (new piece, old piece, joints). The two pieces cannot both be right; they are
    -1 if there is nothing wrong.
    """
    for i in range(len(move)):
        p = _at(grid, g, move[i, 1], move[i, 2])
        if p >= 0:
            return move[i, 0], p, 0
    new, old = _border_clash(puzzle, grid, g, move)
    if new >= 0:
        return new, old, 0
    joints = 0
    for i in range(len(move)):
        p, t = move[i, 0], move[i, 3]
        for d in range(4):
            q = _at(grid, g, move[i, 1] + DOWN[d], move[i, 2] + ACROSS[d])
            if q >= 0:
                if not _joint(puzzle, bans, 4 * p + (d - t) % 4, _facing(grid, q, d + 2)) <= puzzle.poor:
                    return p, q, 0
                joints += 1
    return -1, -1, joints


@njit
def _try_join(puzzle, bans, grid, a, b, firm):
    """Board.try_join. Returns the number of pieces moved, or -1 after a clash."""
    piece, move, note = grid.piece, grid.move, grid.note
    pa, pb = a // 4, b // 4
    g, h = piece[pa, CLUSTER], piece[pb, CLUSTER]
    if g == h:
        d = (a + piece[pa, TURN]) % 4
        beside = _at(grid, g, piece[pa, ROW] + DOWN[d], piece[pa, COL] + ACROSS[d]) == pb
        if beside and _facing(grid, pb, d + 2) == b:
            return 0
        note[CLASH, 0], note[CLASH, 1], note[CLASH, 2], note[CLASH, 3] = pa, pb, -1, -1
        return -1
    if piece[g, SIZE] < piece[h, SIZE]:
        a, b, pa, pb, g, h = b, a, pb, pa, h, g

    # where b's whole cluster lands if edge b is joined to edge a
    d = (a + piece[pa, TURN]) % 4
    k = (d + 2 - b - piece[pb, TURN]) % 4
    r, c = _spin(piece[pb, ROW], piece[pb, COL], k)
    down, across = piece[pa, ROW] + DOWN[d] - r, piece[pa, COL] + ACROSS[d] - c
    count, p = 0, h
    while p >= 0:
        r, c = _spin(piece[p, ROW], piece[p, COL], k)
        move[count, 0], move[count, 1], move[count, 2] = p, r + down, c + across
        move[count, 3] = (piece[p, TURN] + k) % 4
        count, p = count + 1, piece[p, AFTER]

    new, old, joints = _check(puzzle, bans, grid, g, move[:count])
    if new >= 0:
        note[CLASH, 0], note[CLASH, 1], note[CLASH, 2], note[CLASH, 3] = pb, new, pa, old
        return -1
    if not firm and joints < 2:
        return 0
    for d in range(4):
        if note[FAR, d] > piece[g, REACH + d]:
            piece[g, REACH + d], piece[g, REACH_BY + d] = note[FAR, d], note[FAR_BY, d]
        if piece[g, WALL + d] == NOWHERE and note[NEW_WALL, d] != NOWHERE:
            piece[g, WALL + d], piece[g, WALL_BY + d] = note[NEW_WALL, d], note[NEW_WALL_BY, d]
    for i in range(count):
        _put(grid, g, move[i, 0], move[i, 1], move[i, 2], move[i, 3])
    piece[piece[g, TAIL], AFTER], piece[g, TAIL] = h, piece[h, TAIL]
    piece[g, SIZE] += piece[h, SIZE]
    piece[pa, LINK + a % 4], piece[pb, LINK + b % 4] = b, a
    return count


@njit
def _add_row(table, count, row):
    """The table with one more row, moved to a larger array if it was full."""
    if count == len(table):
        larger = np.empty((2 * count, 4), np.int64)
        for i in range(count):
            for k in range(4):
                larger[i, k] = table[i, k]
        table = larger
    for k in range(4):
        table[count, k] = row[k]
    return table


# ------------------------------------------------------------- filling the gaps

# What is known about a gap, as rows of an array with one column per cell. The best placement
# is written as 4 * piece + turn.
IS_GAP, KNOWN, BACKED, CHOICE, RIVAL = range(5)
NOT_YET, NOTHING_FITS, HAS_CHOICE = range(3)  # values of KNOWN


@njit
def _open_around(grid, base, r, c, top, left, about):
    """A piece has landed in a cell, so look again at the gaps around it."""
    about[IS_GAP, r - top, c - left] = about[KNOWN, r - top, c - left] = 0
    for d in range(4):
        if _at(grid, base, r + DOWN[d], c + ACROSS[d]) < 0:
            i, j = r + DOWN[d] - top, c + ACROSS[d] - left
            about[IS_GAP, i, j], about[KNOWN, i, j] = 1, NOT_YET


@njit
def _look_at(puzzle, bans, grid, base, r, c, trying_all, refused, tried, stamp, ways, costs):
    """Filler._best for one gap. Leaves the cheapest placement and the cheapest one of any
    other piece at the front of `ways` and `costs`, -1 if there is none. Returns the number
    of neighbours."""
    piece, near, n = grid.piece, puzzle.near, len(grid.piece)
    facing, around, blocked = [-1, -1, -1, -1], 0, False
    for d in range(4):
        q = _at(grid, base, r + DOWN[d], c + ACROSS[d])
        if q >= 0:
            facing[d], around = _facing(grid, q, d + 2), around + 1
            if puzzle.edge[facing[d], KIND] == FLAT:
                blocked = True

    # candidates: the partners of the edges around, or all pieces that are left
    count = 0
    for k in range(len(refused)):
        if refused[k, 0] == r and refused[k, 1] == c:
            tried[refused[k, 2]] = stamp
    for d in range(4 if not blocked and not trying_all else 0):
        for k in range(near.shape[1] if facing[d] >= 0 else 0):
            o = near[facing[d], k]
            if o < 0:
                break
            way = o // 4 * 4 + (d - o) % 4
            if piece[o // 4, CLUSTER] != base and tried[way] != stamp and not _banned(bans, facing[d], o):
                tried[way], ways[count], costs[count] = stamp, way, 0.0
                count += 1
    for way in range(4 * n if not blocked and trying_all else 0):
        if piece[way // 4, CLUSTER] != base and tried[way] != stamp:
            ways[count], costs[count] = way, 0.0
            count += 1

    # keep those that fit on every side
    for d in range(4):
        if facing[d] >= 0:
            candidates, count = count, 0
            for i in range(candidates):
                way = ways[i]
                o = way // 4 * 4 + (d - way) % 4
                cost = _known(puzzle, bans, facing[d], o)
                if cost != cost:  # calling _joint for all of them would nearly double the time of an attempt
                    cost = _joint(puzzle, bans, facing[d], o)
                if cost <= puzzle.poor:
                    ways[count], costs[count] = way, costs[i] + cost
                    count += 1

    # take the cheapest first, until two different pieces fit the border as well
    found = 0
    while found < 2:
        k = -1
        for i in range(found, count):
            if k < 0 or costs[i] < costs[k] or (costs[i] == costs[k] and ways[i] < ways[k]):
                k = i
        if k < 0:
            ways[found] = -1
            break
        way, cost = ways[k], costs[k]
        if found == 0 or way // 4 != ways[0] // 4:
            grid.move[0, 0], grid.move[0, 1], grid.move[0, 2], grid.move[0, 3] = way // 4, r, c, way % 4
            if _border_clash(puzzle, grid, base, grid.move[:1])[0] < 0:
                ways[k], costs[k] = ways[found], costs[found]
                ways[found], costs[found] = way, cost / around
                found += 1
                continue
        count -= 1
        ways[k], costs[k] = ways[count], costs[count]
    return around


@njit
def _fill(puzzle, bans, grid, base, clash, clashes, stuck):
    """assemble.Filler. Returns (clashes, how many) and marks the pieces around hopeless gaps."""
    piece, n = grid.piece, len(grid.piece)
    most = max(puzzle.rows, puzzle.cols)
    top, left = piece[base, REACH + 2] - most - 1, piece[base, REACH + 1] - most - 1  # cell of about[:, 0, 0]
    about = np.zeros((5, 2 * most + 3, 2 * most + 3), np.int64)
    sure = np.zeros((2 * most + 3, 2 * most + 3))
    p = base
    while p >= 0:
        _open_around(grid, base, piece[p, ROW], piece[p, COL], top, left, about)
        p = piece[p, AFTER]

    refused, refusals = np.empty((16, 4), np.int64), np.int64(0)  # (row, col, placement) whose own cluster does not fit
    tried, stamp = np.zeros(4 * n, np.int64), 0  # the last look at a gap that considered each placement
    ways, costs = np.empty(4 * n + 2, np.int64), np.empty(4 * n + 2)
    trying_all = False
    while piece[base, SIZE] < n:
        if not trying_all and n - piece[base, SIZE] <= puzzle.small_leftover:
            trying_all = True
            about[KNOWN] = NOT_YET

        # the clearest choice among all gaps, preferring those with at least two neighbours
        at_i = at_j = -1
        for i in range(-piece[base, REACH] - 1 - top, piece[base, REACH + 2] + 2 - top):
            for j in range(-piece[base, REACH + 3] - 1 - left, piece[base, REACH + 1] + 2 - left):
                if not about[IS_GAP, i, j]:
                    continue
                if about[KNOWN, i, j] == HAS_CHOICE:
                    first, second = about[CHOICE, i, j] // 4, about[RIVAL, i, j] // 4
                    if piece[first, CLUSTER] == base or (second >= 0 and piece[second, CLUSTER] == base):
                        about[KNOWN, i, j] = NOT_YET
                if about[KNOWN, i, j] == NOT_YET:
                    stamp += 1
                    r, c = i + top, j + left
                    around = _look_at(
                        puzzle, bans, grid, base, r, c, trying_all, refused[:refusals], tried, stamp, ways, costs
                    )
                    about[KNOWN, i, j] = HAS_CHOICE if ways[0] >= 0 else NOTHING_FITS
                    if ways[0] >= 0:
                        about[BACKED, i, j], about[CHOICE, i, j], about[RIVAL, i, j] = around >= 2, ways[0], ways[1]
                        sure[i, j] = (costs[1] if ways[1] >= 0 else puzzle.poor) / max(costs[0], 1e-9)
                if about[KNOWN, i, j] == HAS_CHOICE:
                    ahead = 1 if at_i < 0 else about[BACKED, i, j] - about[BACKED, at_i, at_j]
                    if ahead > 0 or (ahead == 0 and sure[i, j] >= sure[at_i, at_j]):
                        at_i, at_j = i, j

        if at_i >= 0:
            r, c, way = at_i + top, at_j + left, about[CHOICE, at_i, at_j]
            low, mine, theirs = np.inf, np.int64(-1), np.int64(-1)
            for d in range(4):
                q = _at(grid, base, r + DOWN[d], c + ACROSS[d])
                if q >= 0:
                    a, b = _facing(grid, q, d + 2), way // 4 * 4 + (d - way) % 4
                    cost = _joint(puzzle, bans, a, b)
                    if theirs < 0 or cost < low or (cost == low and a < theirs):
                        low, mine, theirs = cost, b, a
            moved = _try_join(puzzle, bans, grid, theirs, mine, np.bool_(True))
            for i in range(moved):
                _open_around(grid, base, grid.move[i, 1], grid.move[i, 2], top, left, about)
            if moved < 0:
                note = grid.note
                note[REFUSED, 0], note[REFUSED, 1], note[REFUSED, 2] = r, c, way
                clash = _add_row(clash, clashes, note[CLASH])
                refused = _add_row(refused, refusals, note[REFUSED])
                clashes, refusals = clashes + 1, refusals + 1
                about[KNOWN, at_i, at_j] = NOT_YET
            continue

        # Nothing fits whole. Break up the smallest cluster that was in the way and retry.
        smallest, lowest = np.int64(-1), np.int64(-1)
        for k in range(refusals):
            g = piece[refused[k, 2] // 4, CLUSTER]
            if g == base or piece[g, SIZE] == 1:
                continue
            low = p = g
            while p >= 0:
                low, p = min(low, p), piece[p, AFTER]
            if smallest >= 0 and piece[g, SIZE] == piece[smallest, SIZE] and low >= lowest:
                continue
            if smallest < 0 or piece[g, SIZE] <= piece[smallest, SIZE]:
                smallest, lowest = g, low
        if smallest < 0:
            break
        p = smallest
        while p >= 0:
            single, p = p, piece[p, AFTER]
            _alone(puzzle, grid, single)
        for k in range(refusals):
            about[KNOWN, refused[k, 0] - top, refused[k, 1] - left] = NOT_YET
        refusals = np.int64(0)

    stuck[:] = False
    if piece[base, SIZE] < n:
        for i in range(about.shape[1]):
            for j in range(about.shape[2]):
                if not about[IS_GAP, i, j]:
                    continue
                around, blocked = 0, False
                for d in range(4):
                    q = _at(grid, base, i + top + DOWN[d], j + left + ACROSS[d])
                    if q >= 0:
                        around += 1
                        if puzzle.edge[_facing(grid, q, d + 2), KIND] == FLAT:
                            blocked = True
                for d in range(4 if around >= 2 and not blocked else 0):
                    q = _at(grid, base, i + top + DOWN[d], j + left + ACROSS[d])
                    if q >= 0:
                        stuck[q] = True
    return clash, clashes


# -------------------------------------------------------------- one whole attempt


@njit
def _votes(piece, clash, clashes, stuck):
    """How many clashes each accepted joint could explain, counted at its lower edge.

    A clash means that one of the joints linking two pieces is wrong. Pieces hemming in a
    gap that accepts nothing make their joints suspect as well.
    """
    n = len(piece)
    up, depth, tree = np.full(n, -1), np.zeros(n, np.int64), np.full(n, -1)
    queue, tally = np.empty(n, np.int64), np.zeros(4 * n, np.int64)
    for root in range(n):
        if tree[root] >= 0:
            continue
        tree[root], queue[0], start, stop = root, root, 0, 1
        while start < stop:
            p = queue[start]
            start += 1
            for d in range(4):
                o = piece[p, LINK + d]
                if o >= 0 and tree[o // 4] < 0:
                    tree[o // 4], up[o // 4], depth[o // 4], queue[stop] = root, o, depth[p] + 1, o // 4
                    stop += 1
    for i in range(clashes):
        for half in (0, 2):
            p, q = clash[i, half], clash[i, half + 1]
            if p < 0 or tree[p] != tree[q]:
                continue
            while p != q:
                if depth[p] < depth[q]:
                    p, q = q, p
                other = piece[p, LINK + up[p] % 4]
                tally[min(up[p], other)] += 1
                p = other // 4
    for p in range(n):
        for d in range(4 if stuck[p] else 0):
            if piece[p, LINK + d] >= 0:
                tally[min(4 * p + d, piece[p, LINK + d])] += 1
    return tally


@njit(nogil=True, cache=True)
def _attempt(puzzle, bans, studs, sockets, firm, fill):
    """Grow from the given mutual best matches, then fill if asked to.

    Bans steer how the puzzle comes together. They may have caught a true joint, so once no
    other piece fits, the last gaps are filled without them.

    Returns (rows of grid.piece, name of the largest cluster, its score, clashes, and for
    every joint worth doubting: its edges, its votes, how clearly it was the best choice).
    """
    grid = _new_grid(puzzle)
    piece, note = grid.piece, grid.note
    clash, clashes = np.empty((64, 4), np.int64), np.int64(0)
    for i in range(len(studs)):
        if _try_join(puzzle, bans, grid, studs[i], sockets[i], firm[i]) < 0:
            clash = _add_row(clash, clashes, note[CLASH])
            clashes += 1
    base = np.int64(0)
    for p in range(len(piece)):
        if piece[piece[p, CLUSTER], SIZE] > piece[base, SIZE]:
            base = piece[p, CLUSTER]
    stuck = np.zeros(len(piece), np.bool_)
    if fill:
        clash, clashes = _fill(puzzle, bans, grid, base, clash, clashes, stuck)
        if piece[base, SIZE] < len(piece) and len(bans):
            clash, clashes = _fill(puzzle, bans[:0], grid, base, clash, clashes, stuck)

    # every joint in the cluster adds the more, the better it fits
    score, p = 0.0, base
    while p >= 0:
        for d in (1, 2):
            q = _at(grid, base, piece[p, ROW] + DOWN[d], piece[p, COL] + ACROSS[d])
            if q >= 0:
                score += 1 - _joint(puzzle, bans[:0], _facing(grid, p, d), _facing(grid, q, d + 2)) / puzzle.poor
        p = piece[p, AFTER]

    tally = _votes(piece, clash, clashes, stuck)
    lower = np.nonzero(tally)[0]
    upper, sure = np.empty(len(lower), np.int64), np.empty(len(lower))
    for i in range(len(lower)):
        a = lower[i]
        b = upper[i] = piece[a // 4, LINK + a % 4]
        sure[i] = min(_rival(puzzle, bans, a, b), _rival(puzzle, bans, b, a)) / max(_joint(puzzle, bans, a, b), 1e-9)
    return piece, base, score, clashes, lower, upper, tally[lower], sure


# ---------------------------------------------------------------------- repair


@dataclass
class Attempt:
    banned: frozenset  # (stud, socket) pairs
    spots: dict  # piece -> (row, col, quarter turns clockwise)
    score: float  # 1 for every joint that fits perfectly, 0 for one that barely passes
    clashes: int
    suspects: list  # (stud, socket) pairs, the most doubtful first

    @property
    def placed(self):
        return len(self.spots)


class Workshop:
    """Runs attempts, many at a time."""

    def __init__(self, graph: MatchGraph, rows, cols):
        graph.allow_all_joints()
        self.graph, self.count = graph, len(graph.kind) // 4
        self.puzzle = Puzzle(
            edge_table(graph), graph.cost, fit_data(graph), graph.near, graph.near_cost, float(graph.poor), rows, cols,
            graph.settings.small_leftover,
        )  # fmt: skip
        self.made = 0

    def attempts(self, bans, fill=True):
        self.made += len(bans)
        return on_every_core(lambda banned: self._run(banned, fill), bans)

    def _run(self, banned, fill):
        squares, sure, studs, sockets = self.graph.mutual_best(banned)
        firm = (squares > 0) | (sure >= self.graph.settings.min_confidence)
        bans = np.array(sorted(banned), np.int64).reshape(-1, 2)
        piece, base, score, clashes, a, b, votes, sure = _attempt(self.puzzle, bans, studs, sockets, firm, fill)
        placed = np.nonzero(piece[:, CLUSTER] == base)[0]
        spots = dict(zip(placed.tolist(), map(tuple, piece[placed, ROW : TURN + 1].tolist())))
        order = np.lexsort((sure, -votes))
        suspects = [self.graph.link(*joint) for joint in zip(a[order].tolist(), b[order].tolist())]
        # rounded, so that the same layout always gets the same score, whatever order it grew in
        return Attempt(frozenset(banned), spots, round(score, 6), clashes, suspects)


def repair(graph: MatchGraph, rows, cols, watch=unwatched):
    """Ban the joints that best explain what went wrong. Returns (best attempt, attempts made)."""
    watch("repair", 0)
    shop, settings = Workshop(graph, rows, cols), graph.settings
    several = settings.repair_tries
    (best,) = shop.attempts([()])
    watch("layout", best.spots)
    if best.placed == shop.count:
        return best, shop.made

    # First ban joints until as few mutual best matches as possible clash. A false joint sits
    # on the path of many clashes at once, so banning it clears more of them than banning a
    # true joint next to it.
    (grown,) = shop.attempts([()], fill=False)
    while grown.suspects:
        found = shop.attempts([grown.banned | {joint} for joint in grown.suspects[:several]], fill=False)
        fewest = min(found, key=lambda a: a.clashes)
        if fewest.clashes >= grown.clashes:
            break
        grown = fewest
        watch("repair", shop.made)

    # Then fill the gaps. While pieces are left over, change the bans of the most promising
    # attempts: lift one, in case it caught a true joint, or doubt one more joint.
    waiting, seen, idle = [best], {best.banned}, 0
    changes = [grown.banned] if grown.banned else []
    while True:
        seen.update(changes)
        waiting = sorted(waiting + shop.attempts(changes), key=lambda a: a.score, reverse=True)
        idle += 1
        if waiting and waiting[0].score > best.score:
            best, idle = waiting[0], 0
            watch("layout", best.spots)
        watch("repair", shop.made)
        if best.placed == shop.count or not waiting or idle > settings.repair_patience:
            return best, shop.made
        changes = []
        for a in waiting[: settings.repair_width]:
            changes += [a.banned - {joint} for joint in sorted(a.banned)]
            changes += [a.banned | {joint} for joint in a.suspects[:several]]
        changes = [banned for banned in dict.fromkeys(changes) if banned not in seen]
        waiting = waiting[settings.repair_width :]
