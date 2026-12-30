"""Pieces on a grid, grouped into rigid clusters, and the rules for joining them.

Directions are 0 up, 1 right, 2 down, 3 left. A piece with turn t has been rotated
t quarter turns clockwise, so its side s faces direction (s + t) % 4.
"""

from collections import Counter, deque

from .match import MatchGraph
from .shapes import FLAT

STEP = ((-1, 0), (0, 1), (1, 0), (0, -1))


def spin(r, c, k):
    """Rotate a cell about the origin by k quarter turns clockwise."""
    k %= 4
    if k == 0:
        return r, c
    if k == 1:
        return c, -r
    if k == 2:
        return -r, -c
    return -c, r


def outward(r, c, d):
    """How far a cell lies in direction d."""
    return (-r, c, r, -c)[d]


class Cluster:
    def __init__(self):
        self.cells = {}  # (row, col) -> piece
        self.reach = [None] * 4  # (distance, piece) furthest out in each direction
        self.wall = [None] * 4  # (distance, piece) of the flat side facing each way


class Board:
    def __init__(self, graph: MatchGraph, rows, cols, missing=0):
        self.graph = graph
        self.rows, self.cols, self.missing = rows, cols, missing
        self.count = len(graph.edges.kind) // 4
        self.kind = graph.kind
        self.spot = [(0, 0, 0)] * self.count  # row, col, turn within the cluster
        self.group = []
        self.links = [{} for _ in range(self.count)]  # accepted joints, as a forest
        self.conflicts = []  # stretches of the forest that hold at least one mistake
        for p in range(self.count):
            cluster = Cluster()
            self.group.append(cluster)
            self._add(cluster, [(p, 0, 0, 0)])

    # --------------------------------------------------------------- geometry

    def edge_facing(self, piece, d, turn=None):
        if turn is None:
            turn = self.spot[piece][2]
        return 4 * piece + (d - turn) % 4

    def flat_facing(self, piece, d, turn=None):
        return self.kind[self.edge_facing(piece, d, turn)] == FLAT

    def neighbours(self, cluster, r, c):
        """[(direction, piece)] placed next to a cell."""
        found = []
        for d, (dr, dc) in enumerate(STEP):
            other = cluster.cells.get((r + dr, c + dc))
            if other is not None:
                found.append((d, other))
        return found

    def _extent(self, moves):
        reach, wall = [None] * 4, [None] * 4
        for p, r, c, t in moves:
            for d in range(4):
                out = outward(r, c, d)
                if reach[d] is None or out > reach[d][0]:
                    reach[d] = (out, p)
                if self.flat_facing(p, d, t):
                    if wall[d] is None or out > wall[d][0]:
                        wall[d] = (out, p)
        return reach, wall

    def _add(self, cluster, moves):
        reach, wall = self._extent(moves)
        for d in range(4):
            if cluster.reach[d] is None or reach[d][0] > cluster.reach[d][0]:
                cluster.reach[d] = reach[d]
            if cluster.wall[d] is None:
                cluster.wall[d] = wall[d]
        for p, r, c, t in moves:
            cluster.cells[r, c] = p
            self.spot[p] = (r, c, t)
            self.group[p] = cluster

    def _size_fits(self, reach, wall):
        high = reach[0][0] + reach[2][0] + 1
        wide = reach[1][0] + reach[3][0] + 1
        for full_h, full_w in {(self.rows, self.cols), (self.cols, self.rows)}:
            if high > full_h or wide > full_w:
                continue
            both_h = wall[0] is not None and wall[2] is not None
            both_w = wall[1] is not None and wall[3] is not None
            if (high == full_h) == both_h and (wide == full_w) == both_w:
                return True
        return False

    def check(self, cluster, moves):
        """Test adding placed pieces to a cluster.

        Returns (costs of the new joints, None), or (None, (new piece, old piece))
        naming two pieces that cannot both be right.
        """
        cells = cluster.cells
        for p, r, c, _ in moves:
            if (r, c) in cells:
                return None, (p, cells[r, c])

        reach, wall = self._extent(moves)
        joined_reach, joined_wall = [], []
        for d in range(4):
            far = max(reach[d], cluster.reach[d], key=lambda x: x[0])
            mine, theirs = wall[d], cluster.wall[d]
            if mine and theirs and mine[0] != theirs[0]:
                return None, (mine[1], theirs[1])
            line = mine or theirs
            if line and far[0] > line[0]:
                # something sticks out past the straight border
                if mine and cluster.reach[d][0] > line[0]:
                    return None, (mine[1], cluster.reach[d][1])
                return None, (reach[d][1], line[1])
            if line:
                for p, r, c, t in moves:
                    if outward(r, c, d) == line[0] and not self.flat_facing(p, d, t):
                        return None, (p, (theirs or cluster.reach[d])[1])
                if theirs is None:
                    for (r, c), p in cells.items():
                        if outward(r, c, d) == line[0] and not self.flat_facing(p, d):
                            return None, (mine[1], p)
            joined_reach.append(far)
            joined_wall.append(line)
        if not self._size_fits(joined_reach, joined_wall):
            d = max(range(4), key=lambda d: reach[d][0] - cluster.reach[d][0])
            return None, (reach[d][1], cluster.reach[(d + 2) % 4][1])

        costs = []
        for p, r, c, t in moves:
            for d, other in self.neighbours(cluster, r, c):
                cost = self.graph.joint(
                    self.edge_facing(p, d, t), self.edge_facing(other, (d + 2) % 4)
                )
                if cost > self.graph.poor:
                    return None, (p, other)
                costs.append(cost)
        return costs, None

    # ---------------------------------------------------------------- joining

    def moves_for(self, a, b):
        """Where b's whole cluster lands if edge b is joined to edge a."""
        pa, pb = a // 4, b // 4
        r, c, t = self.spot[pa]
        d = (a + t) % 4
        target = (r + STEP[d][0], c + STEP[d][1])
        rb, cb, tb = self.spot[pb]
        k = (d + 2 - b - tb) % 4
        rs, cs = spin(rb, cb, k)
        dr, dc = target[0] - rs, target[1] - cs
        moves = []
        for (r, c), p in self.group[pb].cells.items():
            r2, c2 = spin(r, c, k)
            moves.append((p, r2 + dr, c2 + dc, (self.spot[p][2] + k) % 4))
        return moves

    def try_join(self, a, b, accept=lambda costs: True):
        """Join two edges, moving the smaller cluster. Returns True if joined.

        A clash is recorded so repair can trace it. `accept` can still turn down a
        legal joint, which is not a clash.
        """
        pa, pb = a // 4, b // 4
        if self.group[pa] is self.group[pb]:
            r, c, t = self.spot[pa]
            d = (a + t) % 4
            beside = self.group[pa].cells.get((r + STEP[d][0], c + STEP[d][1])) == pb
            if beside and self.edge_facing(pb, (d + 2) % 4) == b:
                return True
            self.conflicts.append(((pa, pb),))
            return False
        if len(self.group[pa].cells) < len(self.group[pb].cells):
            a, b, pa, pb = b, a, pb, pa
        moves = self.moves_for(a, b)
        costs, clash = self.check(self.group[pa], moves)
        if clash:
            new, old = clash
            self.conflicts.append(((pb, new), (pa, old)))
            return False
        if not accept(costs):
            return False
        self._add(self.group[pa], moves)
        self.links[pa][pb] = (a, b)
        self.links[pb][pa] = (a, b)
        return True

    def dissolve(self, cluster):
        """Break a cluster back into single pieces."""
        for p in list(cluster.cells.values()):
            self.links[p] = {}
            single = Cluster()
            self._add(single, [(p, 0, 0, 0)])

    # -------------------------------------------------------------- reporting

    def largest(self):
        return max({id(g): g for g in self.group}.values(), key=lambda g: len(g.cells))

    def _path(self, start, goal):
        """Accepted joints between two pieces, or [] if they are not linked."""
        if start == goal:
            return []
        came = {start: None}
        queue = deque([start])
        while queue:
            p = queue.popleft()
            for q in self.links[p]:
                if q not in came:
                    came[q] = p
                    if q == goal:
                        path = []
                        while came[q] is not None:
                            path.append(self.links[q][came[q]])
                            q = came[q]
                        return path
                    queue.append(q)
        return []

    def votes(self):
        """How many clashes each accepted joint could explain."""
        tally = Counter()
        for stretches in self.conflicts:
            for start, goal in stretches:
                for a, b in self._path(start, goal):
                    tally[min(a, b), max(a, b)] += 1
        return tally

    def joints(self, cluster):
        """[(edge, edge, cost)] for every pair of touching sides in a cluster."""
        found = []
        for (r, c), p in cluster.cells.items():
            for d in (1, 2):
                q = cluster.cells.get((r + STEP[d][0], c + STEP[d][1]))
                if q is not None:
                    a, b = self.edge_facing(p, d), self.edge_facing(q, d + 2)
                    found.append((a, b, self.graph.joint(a, b)))
        return found
