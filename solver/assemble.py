"""Stage 6: turn scored joints into a finished grid.

1. grow:   join mutual best matches, starting with those that close 2x2 squares
           (Kruskal's spanning tree with geometric checks)
2. fill:   if only a few pieces are left, place them into the gaps, judged against
           all neighbours at once
3. beam:   otherwise, or if that falls short, refill the grid row by row on the GPU,
           keeping the best partial grids at each step (dynamic programming)
4. repair: if that also falls short, trace clashes back to the joint that best
           explains them, ban it and redo 1 and 2
"""

from dataclasses import dataclass, field

import cupy as cp
import numpy as np

from .board import STEP, Board, spin
from .gpu import groups
from .match import MatchGraph
from .shapes import FLAT, STUD

SMALL_LEFTOVER = 40  # with this few pieces left, try them all in every gap
SUSPECTS = 8  # joints compared before each ban


@dataclass
class Solution:
    rows: int
    cols: int
    missing: int
    spots: dict  # piece -> (row, col, quarter turns clockwise)
    joints: list  # (edge, edge, cost)
    unplaced: list
    method: str
    log: dict = field(default_factory=dict)

    @property
    def complete(self):
        return not self.unplaced


# ------------------------------------------------------------------------ grow


def grow(board: Board):
    graph = board.graph
    joined = 0
    for squares, sure, a, b in graph.mutual_best():
        # A shaky joint must be backed by a second one; otherwise fill decides later.
        firm = squares or sure >= graph.settings.min_confidence
        joined += board.try_join(a, b, lambda costs: firm or len(costs) >= 2)
    return joined


# ------------------------------------------------------------------------ fill


class Filler:
    def __init__(self, board: Board):
        self.board = board
        self.graph = board.graph
        self.base = board.largest()
        self.cache = {}
        self.refused = set()  # (cell, piece, turn) whose own cluster does not fit
        self.gaps = set()
        self.placed = 0
        for cell in self.base.cells:
            self._open_around(cell)

    def _open_around(self, cell):
        self.gaps.discard(cell)
        self.cache.pop(cell, None)
        for dr, dc in STEP:
            near = (cell[0] + dr, cell[1] + dc)
            if near not in self.base.cells:
                self.gaps.add(near)
                self.cache.pop(near, None)

    def _options(self, cell, spare):
        """[(mean cost, piece, turn)] legal in this gap, best first."""
        board, graph = self.board, self.graph
        around = board.neighbours(self.base, *cell)
        tries = set()
        for d, other in around:
            facing = board.edge_facing(other, (d + 2) % 4)
            if graph.kind[facing] == FLAT:
                return []
            for _, partner in graph.options(facing):
                if board.group[partner // 4] is not self.base:
                    tries.add((partner // 4, (d - partner) % 4))
        if spare is not None:
            tries.update((p, t) for p in spare for t in range(4))
        found = []
        for p, t in tries:
            if (cell, p, t) in self.refused:
                continue
            costs, clash = board.check(self.base, [(p, *cell, t)])
            if clash is None:
                found.append((float(np.mean(costs)), p, t))
        found.sort()
        return found

    def _best(self, cell, spare):
        """((backed by 2+, confidence), piece, turn, rival) or None."""
        if cell in self.cache:
            kept = self.cache[cell]
            if kept is None:
                return None
            gone = any(p is not None and self.board.group[p] is self.base for p in kept[1:4:2])
            if not gone:
                return kept
        found = self._options(cell, spare)
        if not found:
            self.cache[cell] = None
            return None
        cost, p, t = found[0]
        rival = next((f for f in found if f[1] != p), None)
        sure = (rival[0] if rival else self.graph.poor) / max(cost, 1e-9)
        backed = len(self.board.neighbours(self.base, *cell)) >= 2
        kept = ((backed, sure), p, t, rival[1] if rival else None)
        self.cache[cell] = kept
        return kept

    def _place(self, cell, p, t):
        """Put piece p, with anything already joined to it, into a gap."""
        board = self.board
        around = board.neighbours(self.base, *cell)
        pairs = []
        for d, other in around:
            mine, theirs = board.edge_facing(p, d, t), board.edge_facing(other, (d + 2) % 4)
            pairs.append((self.graph.joint(mine, theirs), theirs, mine))
        _, theirs, mine = min(pairs)
        before = set(self.base.cells)
        if not board.try_join(theirs, mine):
            return False
        for new in set(self.base.cells) - before:
            self._open_around(new)
            self.placed += 1
        return True

    def run(self):
        board = self.board
        trying_all = False
        while len(self.base.cells) < board.count:
            left = board.count - len(self.base.cells)
            spare = None
            if left <= SMALL_LEFTOVER:
                if not trying_all:
                    trying_all = True
                    self.cache.clear()
                spare = [p for p in range(board.count) if board.group[p] is not self.base]
            choices = []
            for cell in self.gaps:
                best = self._best(cell, spare)
                if best:
                    choices.append((best[0], cell, best[1], best[2]))
            if choices:
                _, cell, p, t = max(choices)
                if not self._place(cell, p, t):
                    self.refused.add((cell, p, t))
                    self.cache.pop(cell, None)
                continue
            # Nothing fits whole. Break up a cluster that was in the way and retry.
            blocked = [board.group[p] for _, p, _ in self.refused]
            blocked = [g for g in blocked if g is not self.base and len(g.cells) > 1]
            if not blocked:
                break
            board.dissolve(min(blocked, key=lambda g: len(g.cells)))
            self.refused.clear()
            self.cache.clear()
        return self.placed

    def stuck_pieces(self):
        """Pieces around gaps that are hemmed in yet accept nothing."""
        found = set()
        for cell in self.gaps:
            around = self.board.neighbours(self.base, *cell)
            facing = [self.board.edge_facing(p, (d + 2) % 4) for d, p in around]
            if len(around) >= 2 and all(self.graph.kind[e] != FLAT for e in facing):
                found.update(p for _, p in around)
        return found


# ---------------------------------------------------------------------- repair


@dataclass
class Attempt:
    board: Board
    base: object
    grown: int
    suspects: list

    @property
    def placed(self):
        return len(self.base.cells)

    @property
    def complete(self):
        return self.placed == self.board.count

    @property
    def spots(self):
        return {p: self.board.spot[p] for p in self.base.cells.values()}

    @property
    def merit(self):
        return self.placed, -len(self.board.conflicts)


def ranked(graph, tally):
    """Joints most worth doubting first."""
    return sorted(tally, key=lambda j: (-tally[j], graph.confidence(*j), j))


def attempt(graph, dims, most=None):
    """Grow and fill once, with whatever joints are currently banned.

    With more than `most` pieces left over after growing, filling is not tried.
    """
    board = Board(graph, *dims)
    grow(board)
    grown = len(board.largest().cells)
    if most is not None and board.count - grown > most:
        return Attempt(board, board.largest(), grown, [])
    filler = Filler(board)
    filler.run()
    suspects = []
    if len(filler.base.cells) < board.count:
        tally = board.votes()
        for p in filler.stuck_pieces():
            for a, b in board.links[p].values():
                tally[min(a, b), max(a, b)] += 1
        suspects = ranked(graph, tally)
    return Attempt(board, filler.base, grown, suspects)


def as_link(graph, a, b):
    return (a, b) if graph.kind[a] == STUD else (b, a)


def untangle(graph, dims):
    """Ban joints until as few mutual best matches as possible clash.

    A clash means the accepted joints linking two pieces contradict another match,
    so one of them is wrong. A false joint sits on the path of many clashes at once,
    so banning it clears more of them than banning a true joint next to it.
    """

    def regrow(banned):
        graph.blocked = banned
        board = Board(graph, *dims)
        grow(board)
        return board

    rounds = 0
    kept = graph.blocked
    board = regrow(kept)
    while board.conflicts:
        best = None
        for suspect in ranked(graph, board.votes())[:SUSPECTS]:
            rounds += 1
            banned = kept | {as_link(graph, *suspect)}
            now = regrow(banned)
            if best is None or len(now.conflicts) < len(best[0].conflicts):
                best = now, banned
        if best is None or len(best[0].conflicts) >= len(board.conflicts):
            break
        board, kept = best
    graph.blocked = kept
    return rounds


def repair(graph, first: Attempt, dims):
    """Ban the joints that best explain what went wrong. Returns (attempt, rounds)."""
    rounds = untangle(graph, dims)
    best = attempt(graph, dims) if graph.blocked else first
    if best.merit < first.merit:
        best, graph.blocked = first, set()
    kept, tried, fails = graph.blocked, set(), 0
    tries = max(5, min(graph.settings.repair_tries, 4000 // best.board.count))
    while not best.complete and fails < tries:
        # First lift bans, in case a true joint was caught; then doubt more joints.
        options = [kept - {link} for link in sorted(kept)]
        options += [kept | {as_link(graph, *s)} for s in best.suspects]
        banned = next((frozenset(o) for o in options if frozenset(o) not in tried), None)
        if banned is None:
            break
        tried.add(banned)
        rounds += 1
        graph.blocked = set(banned)
        now = attempt(graph, dims)
        if now.merit > best.merit:
            best, kept, fails = now, graph.blocked, 0
        else:
            fails += 1
    graph.blocked = kept
    return best, rounds


# ------------------------------------------------------------------------ beam

# Layout of the argument shared by the kernels in beam.cu
_POINTERS = (
    "table kind rank offset first stop near border fits fit_start "
    "cost0 key0 holes0 right0 below0 used0 cost1 key1 holes1 right1 below1 used1 "
    "found_cost found_key found_state found_up found_slot table_key table_best "
    "found_count state_count lowest highest cut histogram trail_parent trail_up"
).split()
_NUMBERS = "width cols words keep limit table_mask missing".split()
_SHARED = np.dtype([(n, np.uint64) for n in _POINTERS] + [(n, np.int32) for n in _NUMBERS] + [("poor", np.float32)])
BUCKETS = 4096  # as in beam.cu
WAY_UP, WAY_RIGHT, WAY_DOWN, WAY_LEFT = 1, 2, 4, 8


def beam(graph: MatchGraph, rows, cols, missing, width):
    """Fill row by row on the GPU, keeping the `width` cheapest partial grids.

    Two partial grids that used the same pieces and show the same open edges have
    the same future, so only the cheaper one is kept (dynamic programming). Shorter
    rows leave fewer open edges to keep track of, so give the longer side as `rows`.
    Returns {piece: (row, col, turn)} for the furthest grid reached.
    """
    run = graph.run
    flat = np.array(graph.kind).reshape(-1, 4) == FLAT
    words = groups(len(flat), 32)
    # border[e] has a bit for each direction that is flat when edge e faces up
    border = sum(np.roll(flat, -d, axis=1) * way for d, way in enumerate((WAY_UP, WAY_RIGHT, WAY_DOWN, WAY_LEFT)))
    border = border.ravel().astype(np.int32)
    fits = np.argsort(border, kind="stable").astype(np.int32)
    fit_start = np.searchsorted(border[fits], np.arange(17)).astype(np.int32)

    keep, steps = graph.settings.keep, rows * cols
    limit = width * (2 * keep + 1)
    slots = 1 << int(np.ceil(np.log2(2 * limit)))
    i32, u32, u64, f32 = np.int32, np.uint32, np.uint64, np.float32
    arrays = {
        "table": graph.table,
        "kind": cp.asarray(graph.kind, i32),
        "rank": cp.asarray(graph.rank, i32),
        "offset": cp.asarray(graph.offset, i32),
        "first": cp.asarray(graph.first, i32),
        "stop": cp.asarray(graph.stop, i32),
        "near": cp.asarray(graph.near, i32),
        "border": cp.asarray(border),
        "fits": cp.asarray(fits),
        "fit_start": cp.asarray(fit_start),
        "found_cost": cp.empty(limit, f32),
        "found_key": cp.empty(limit, u64),
        "found_state": cp.empty(limit, i32),
        "found_up": cp.empty(limit, i32),
        "found_slot": cp.empty(limit, i32),
        "table_key": cp.zeros(slots, u64),
        "table_best": cp.full(slots, 2**64 - 1, u64),
        "found_count": cp.zeros(steps, u32),
        "state_count": cp.zeros(steps + 1, u32),
        "lowest": cp.full(steps, 2**32 - 1, u32),
        "highest": cp.zeros(steps, u32),
        "cut": cp.zeros(steps, u32),
        "histogram": cp.zeros(BUCKETS, u32),
        "trail_parent": cp.empty((steps, width), i32),
        "trail_up": cp.empty((steps, width), i32),
    }
    for half in "01":
        arrays |= {
            "cost" + half: cp.zeros(width, f32),
            "key" + half: cp.zeros(width, u64),
            "holes" + half: cp.zeros(width, i32),
            "right" + half: cp.full(width, -1, i32),
            "below" + half: cp.full((width, cols), -1, i32),
            "used" + half: cp.zeros((width, words), u32),
        }
    arrays["state_count"][0] = 1  # one empty grid to start from
    shared = np.zeros((), _SHARED)
    for name in _POINTERS:
        shared[name] = arrays[name].data.ptr
    for name, value in zip(_NUMBERS, (width, cols, words, keep, limit, slots - 1, missing)):
        shared[name] = value
    shared["poor"] = graph.poor
    shared = shared[()]

    for step in range(steps):
        r, c = divmod(step, cols)
        way = WAY_UP * (r == 0) + WAY_RIGHT * (c == cols - 1) + WAY_DOWN * (r == rows - 1) + WAY_LEFT * (c == 0)
        run.beam_extend(groups(limit, 256), 256, shared, step, r, c, way)
        # only an empty grid, or one with holes, can have a cell with no neighbours
        if step == 0 or (missing and (r == 0 or c == 0)) or missing > 1:
            choices = groups(fit_start[way + 1] - fit_start[way], 256)
            run.beam_begin((width if step else 1) * choices, 256, shared, step, r, c, way)
        run.beam_compare(groups(limit, 256), 256, shared, step)
        run.beam_cut(1, 256, shared, step)
        run.beam_keep(groups(limit, 256), 256, shared, step, c)
    path = cp.zeros(steps + 1, i32)
    run.beam_unwind(1, 32, shared, steps, path)
    filled, *ups = path.get().tolist()
    return {up // 4: (*divmod(k, cols), -up % 4) for k, up in enumerate(ups[:filled]) if up >= 0}


# ----------------------------------------------------------------------- solve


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


def upright(cells, rows, cols):
    """Shift to (0, 0) and turn so that the grid is no taller than it is wide."""
    high = max(r for r, _, _ in cells.values()) - min(r for r, _, _ in cells.values()) + 1
    wide = max(c for _, c, _ in cells.values()) - min(c for _, c, _ in cells.values()) + 1
    k = 1 if high > rows or wide > cols or (high > wide and rows != cols) else 0
    if k and (wide > rows or high > cols):
        k = 0
    turned = {p: (*spin(r, c, k), (t + k) % 4) for p, (r, c, t) in cells.items()}
    r0 = min(r for r, _, _ in turned.values())
    c0 = min(c for _, c, _ in turned.values())
    return {p: (r - r0, c - c0, t) for p, (r, c, t) in turned.items()}


def joints_of(graph, spots):
    at = {(r, c): (p, t) for p, (r, c, t) in spots.items()}
    found = []
    for (r, c), (p, t) in sorted(at.items()):
        for d in (1, 2):
            other = at.get((r + STEP[d][0], c + STEP[d][1]))
            if other:
                a = 4 * p + (d - t) % 4
                b = 4 * other[0] + (d + 2 - other[1]) % 4
                found.append((a, b, graph.joint(a, b)))
    return found


def solve(graph: MatchGraph, size=None) -> Solution:
    kind = graph.edges.kind
    count = len(kind) // 4
    if size:
        rows, cols = sorted(size)
        missing = rows * cols - count
        if missing < 0:
            raise ValueError(f"{count} pieces do not fit a {rows}x{cols} grid")
    else:
        rows, cols, missing = grid_size(count, int((kind == FLAT).sum()))
    dims = (rows, cols, missing)

    graph.blocked = set()
    first = attempt(graph, dims, SMALL_LEFTOVER)
    log = {
        "mutual_matches": len(graph.mutual_best()),
        "largest_cluster_after_growing": first.grown,
        "clashes": len(first.board.conflicts),
        "placed_after_filling": first.placed,
        "repair_rounds": 0,
        "banned_joints": 0,
    }
    method = "grow" if first.placed == first.grown else "grow + fill"
    spots = first.spots
    if len(spots) < count:
        # Matching leaves out the odd true joint. Without it, a wrong grid can look complete.
        graph.score_everything()
    for width in graph.settings.beam_widths:
        if len(spots) == count:
            break
        try:
            found = beam(graph, cols, rows, missing, width)
        except cp.cuda.memory.OutOfMemoryError:
            break  # only a wide beam on a puzzle of many thousands of pieces
        log["placed_by_beam"], log["beam_width"] = len(found), width
        if len(found) > len(spots):
            spots, method = found, "beam"
    if len(spots) < count:
        best, log["repair_rounds"] = repair(graph, attempt(graph, dims), dims)
        log["banned_joints"] = len(graph.blocked)
        log["placed_after_repair"] = best.placed
        if best.placed > len(spots):
            spots, method = best.spots, "repair" if graph.blocked else "grow + fill"

    spots = upright(spots, rows, cols)
    unplaced = [p for p in range(count) if p not in spots]
    return Solution(rows, cols, missing, spots, joints_of(graph, spots), unplaced, method, log)
