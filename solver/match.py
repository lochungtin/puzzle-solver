"""Stage 5: score stud/socket pairs on the GPU and keep the good ones as a graph.

Small puzzles score every pair whose lengths are close. Large ones first use DTW to
pick each edge's nearest candidates, so the closest-point score only runs on a fixed
number of pairs per edge.
"""

import cupy as cp
import numpy as np

from .gpu import groups, kernels
from .settings import Settings
from .shapes import SOCKET, STUD, Edges

BATCH = 400_000  # pairs per launch: about 40 ms, so the desktop stays responsive


class MatchGraph:
    """Edges of pieces are nodes; candidate joints are links with a cost in pixels.

    Studs and sockets are each sorted by length. The sockets that stud s may meet are
    first[s] to stop[s], and the cost of socket k is at offset[s] + k - first[s] in
    `cost`: NaN until scored. `table` is the same on the GPU.
    """

    def __init__(self, edges: Edges, settings: Settings, mode="auto"):
        self.edges = edges
        self.settings = settings
        self.run = kernels(settings)
        self.kind = edges.kind.tolist()
        self.blocked = set()  # (stud, socket) pairs that repair has ruled out
        self.stats = {}

        by_length = np.argsort(edges.length, kind="stable")
        self.studs = by_length[edges.kind[by_length] == STUD]
        self.sockets = by_length[edges.kind[by_length] == SOCKET]
        rank = np.zeros(len(edges.kind), np.int64)
        rank[self.studs] = np.arange(len(self.studs))
        rank[self.sockets] = np.arange(len(self.sockets))
        self.rank = rank.tolist()
        self.first, self.stop = self._runs(self.studs, self.sockets, settings.length_refuse)
        self.offset = np.r_[0, np.cumsum(self.stop - self.first)]
        self._stud_curves = edges.centred[self.studs]
        self._socket_curves = edges.centred[self.sockets]
        self._where = cp.asarray(self.offset, np.int32), cp.asarray(self.first, np.int32)
        self.table = cp.full(int(self.offset[-1]), cp.nan, np.float32)

        close = [
            self._runs(*pair, settings.length_limit)
            for pair in ((self.studs, self.sockets), (self.sockets, self.studs))
        ]
        self.stats["all_pairs"] = len(self.studs) * len(self.sockets)
        self.stats["close_length_pairs"] = int((close[0][1] - close[0][0]).sum())
        self._ranges = [[cp.asarray(x, np.int32) for x in pair] for pair in close]
        pairs = self._candidates(mode)
        self.score(pairs)
        self.stats["scored_pairs"] = len(pairs)
        self.cost = self.table.get()
        self._store()
        best = self.near_cost[self.near[:, 0] >= 0, 0]
        self.typical = float(np.median(best)) if len(best) else 1.0
        self.poor = settings.poor_factor * self.typical

    # ------------------------------------------------------------- candidates

    def _runs(self, mine, others, limit):
        """The run of others[first:stop] whose lengths are within limit of each of mine."""
        a, b = self.edges.length[mine], self.edges.length[others]
        return np.searchsorted(b, a - limit, "left"), np.searchsorted(b, a + limit, "right")

    def _candidates(self, mode):
        """Table positions of the pairs worth scoring."""
        total = self.stats["close_length_pairs"]
        if mode == "auto":
            mode = "full" if total <= self.settings.full_search_limit else "fast"
        self.stats["mode"] = mode
        mark = cp.zeros(len(self.table), np.uint8)
        if mode == "full":
            count = len(self.studs)
            self.run.mark_runs(groups(count, 8), 256, *self._where, *self._ranges[0], count, mark)
        else:
            totals = self.warp_totals()
            self.stats["dtw_runs"] = total
            for by_socket in (0, 1):
                self.nearest(totals, by_socket, mark)
        return cp.flatnonzero(mark).astype(np.uint32)

    def warp_totals(self):
        """The DTW total of every pair of close length, laid out like `table`."""
        totals = cp.full(len(self.table), cp.inf, np.float32)
        self.run.warp_costs(
            groups(len(self.sockets), 32), 256, self._stud_curves, self._socket_curves, *self._where,
            *self._ranges[0], len(self.studs), len(self.sockets), totals,
        )  # fmt: skip
        return totals

    def nearest(self, costs, by_socket, mark=None):
        """(costs, partners) of the best `keep` partners of every stud or socket."""
        keep, count = self.settings.keep, len(self.sockets if by_socket else self.studs)
        best = cp.empty((count, keep), np.float32)
        who = cp.empty((count, keep), np.int32)
        ranges = self._ranges[by_socket]
        self.run.nearest(count, 256, costs, *self._where, *ranges, by_socket, keep, best, who, mark)
        return best, who

    def score(self, pairs):
        """Fill in the costs of some table positions."""
        for start in range(0, len(pairs), BATCH):
            part = pairs[start : start + BATCH]
            self.run.closest_point(
                len(part), self.settings.curve_points, self._stud_curves, self._socket_curves, part,
                *self._where, len(self.studs), self.table,
            )  # fmt: skip

    def _store(self):
        """near[edge] = its best partners, cheapest first, and near_cost their costs."""
        shape = len(self.kind), self.settings.keep
        self.near = np.full(shape, -1)
        self.near_cost = np.full(shape, np.inf)
        for by_socket, (mine, others) in enumerate(((self.studs, self.sockets), (self.sockets, self.studs))):
            cost, who = (x.get() for x in self.nearest(self.table, by_socket))
            self.near[mine] = np.where(who >= 0, others[who], -1)
            self.near_cost[mine] = np.where(who >= 0, cost, np.inf)
        self._lists = {}

    # ------------------------------------------------------------------ links

    def place(self, a, b):
        """Table position of stud a and socket b, or None if their lengths differ too much."""
        s, k = self.rank[a], self.rank[b]
        if self.first[s] <= k < self.stop[s]:
            return int(self.offset[s] + k - self.first[s])
        return None

    def link(self, a, b):
        return (a, b) if self.kind[a] == STUD else (b, a)

    def joint(self, a, b):
        """Cost of joining edges a and b; infinite if they cannot meet."""
        a, b = self.link(a, b)
        if self.kind[a] != STUD or self.kind[b] != SOCKET or a // 4 == b // 4 or (a, b) in self.blocked:
            return np.inf
        at = self.place(a, b)
        if at is None:
            return np.inf
        cost = self.cost.item(at)
        if cost != cost:
            self._score_around(self.rank[a], self.rank[b])
            cost = self.cost.item(at)
        return cost

    def _score_around(self, s, k):
        """Score everything stud s or socket k may meet: the next questions are likely
        to be about the same two edges, and one large launch costs no more than a small one.
        """
        rows = np.arange(np.searchsorted(self.stop, k, "right"), np.searchsorted(self.first, k, "right"))
        at = np.r_[self.offset[s] : self.offset[s + 1], self.offset[rows] + k - self.first[rows]]
        self._refresh(np.unique(at[np.isnan(self.cost[at])]))

    def _refresh(self, at):
        pairs = cp.asarray(at, np.uint32)
        self.score(pairs)
        self.cost[at] = self.table[pairs].get()

    def score_everything(self):
        """Score every pair that could ever be joined, before the beam search."""
        missing = cp.flatnonzero(cp.isnan(self.table)).astype(np.uint32)
        if len(missing):
            self.score(missing)
            self.cost = self.table.get()

    def options(self, edge):
        """[(cost, partner)] for an edge, best first, without blocked pairs."""
        row = self._lists.get(edge)
        if row is None:
            count = int((self.near[edge] >= 0).sum())
            row = list(zip(self.near_cost[edge, :count].tolist(), self.near[edge, :count].tolist()))
            self._lists[edge] = row
        if not self.blocked:
            return row
        return [(c, o) for c, o in row if self.link(edge, o) not in self.blocked]

    def _rival(self, edge, partner):
        for c, o in self.options(edge):
            if o != partner:
                return c
        return self.poor

    def confidence(self, a, b):
        """How far this joint beats the next best choice, for the less sure edge."""
        return min(self._rival(a, b), self._rival(b, a)) / max(self.joint(a, b), 1e-9)

    def mutual_best(self):
        """[(squares, confidence, stud, socket)] where each is the other's best.

        Sorted from most to least trustworthy. `squares` counts the 2x2 blocks the
        joint completes with three other mutual best matches. True joints nearly
        always complete one; a false joint would need three more coincidences.
        """
        edge = np.arange(len(self.kind))
        best, cost = self.near[:, 0].copy(), self.near_cost[:, 0].copy()
        rival = np.where(self.near[:, 1] >= 0, self.near_cost[:, 1], self.poor)
        for e in {e for pair in self.blocked for e in pair}:
            row = self.options(e) + [(np.inf, -1)]
            best[e], cost[e] = row[0][1], row[0][0]
            rival[e] = row[1][0] if len(row) > 2 else self.poor
        mutual = (best >= 0) & (best[best] == edge)
        stud = np.where(mutual & (self.edges.kind == STUD) & (cost <= self.poor))[0]
        socket = best[stud]
        partner = np.full(len(edge) + 1, -1)  # the last entry stands for "no partner"
        partner[stud], partner[socket] = socket, stud

        def beside(e, step):
            return np.where(e >= 0, e // 4 * 4 + (e + step) % 4, -1)

        squares = np.zeros(len(stud), np.int64)
        if self.settings.use_squares:
            for step in (1, -1):
                # c sits next to a's piece and d next to b's, on the same side of the joint
                c, d = partner[beside(stud, step)], partner[beside(socket, -step)]
                squares += (c >= 0) & (d >= 0) & (partner[beside(c, step)] == beside(d, -step))
        sure = np.minimum(rival[stud], rival[socket]) / np.maximum(cost[stud], 1e-9)
        order = np.lexsort((stud, -sure, -squares))
        return list(zip(*(x[order].tolist() for x in (squares, sure, stud, socket))))
