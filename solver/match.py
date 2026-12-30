"""Stage 5: score stud/socket pairs and keep the good ones as a graph.

Small puzzles score every pair whose lengths are close. Large ones first use DTW to
pick each edge's nearest candidates, so the closest-point score only runs on a fixed
number of pairs per edge. An engine does the scoring, on the GPU or on the CPU.
"""

import numpy as np

from .settings import Settings
from .shapes import SOCKET, STUD, Edges


class MatchGraph:
    """Edges of pieces are nodes; candidate joints are links with a cost in pixels.

    Studs and sockets are each sorted by length. The sockets that stud s may meet are
    first[s] to stop[s], and the cost of socket k is at offset[s] + k - first[s] in
    `cost`: NaN until scored.
    """

    def __init__(self, edges: Edges, settings: Settings, engine, mode="auto"):
        self.edges = edges
        self.settings = settings
        self.engine = engine
        self.kind = edges.kind.tolist()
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
        self.cost = np.full(self.offset[-1], np.nan, np.float32)
        # the sockets close in length to each stud, and the studs close to each socket
        self.close = [
            self._runs(*pair, settings.length_limit)
            for pair in ((self.studs, self.sockets), (self.sockets, self.studs))
        ]
        self.scores = engine.Scores(self)

        pairs = self._candidates(mode)
        self.scores.score(pairs)
        self.stats["scored_pairs"] = len(pairs)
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
        low, high = self.close[0]
        total = int((high - low).sum())
        self.stats["all_pairs"] = len(self.studs) * len(self.sockets)
        self.stats["close_length_pairs"] = total
        if mode == "auto":
            mode = "full" if total <= self.settings.full_search_limit else "fast"
        self.stats["mode"] = mode
        marked = np.zeros(len(self.cost), bool)
        if mode == "full":
            start = self.offset[:-1] - self.first
            for a, b in zip((start + low).tolist(), (start + high).tolist()):
                marked[a:b] = True
        else:
            totals = self.scores.warp_totals()
            self.stats["dtw_runs"] = total
            for by_socket in (0, 1):
                _, who = self.scores.nearest(by_socket, totals)
                row, slot = np.nonzero(who >= 0)
                s, k = (who[row, slot], row) if by_socket else (row, who[row, slot])
                marked[self.offset[s] + k - self.first[s]] = True
        return np.flatnonzero(marked)

    def _store(self):
        """near[edge] = its best partners, cheapest first, and near_cost their costs."""
        shape = len(self.kind), self.settings.keep
        self.near = np.full(shape, -1)
        self.near_cost = np.full(shape, np.inf)
        for by_socket, (mine, others) in enumerate(((self.studs, self.sockets), (self.sockets, self.studs))):
            cost, who = self.scores.nearest(by_socket)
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
        if self.kind[a] != STUD or self.kind[b] != SOCKET or a // 4 == b // 4:
            return np.inf
        at = self.place(a, b)
        if at is None:
            return np.inf
        cost = self.cost.item(at)
        if cost != cost:
            self.scores.ask(self.rank[a], self.rank[b])
            cost = self.cost.item(at)
        return cost

    def allow_all_joints(self):
        """Let the beam search and repair use every possible joint, not only the candidates.
        The GPU has to score them all first. The CPU scores them as they are needed."""
        if not self.engine.ON_DEMAND:
            self.scores.complete()

    def options(self, edge):
        """[(cost, partner)] for an edge, best first."""
        row = self._lists.get(edge)
        if row is None:
            count = int((self.near[edge] >= 0).sum())
            row = list(zip(self.near_cost[edge, :count].tolist(), self.near[edge, :count].tolist()))
            self._lists[edge] = row
        return row

    def mutual_best(self, banned=()):
        """Pairs that are each other's best partner, most trustworthy first.

        Returns arrays: squares, confidence, stud, socket. `squares` counts the 2x2 blocks
        the joint completes with three other mutual best matches. True joints nearly always
        complete one; a false joint would need three more coincidences. `confidence` is how
        far the joint beats the next best choice, for the less sure of the two edges.
        Banned (stud, socket) pairs count as if they had never been scored.
        """
        edge = np.arange(len(self.kind))
        best, cost = self.near[:, 0].copy(), self.near_cost[:, 0].copy()
        rival = np.where(self.near[:, 1] >= 0, self.near_cost[:, 1], self.poor)
        for e in {e for pair in banned for e in pair}:
            row = [(c, o) for c, o in self.options(e) if self.link(e, o) not in banned] + [(np.inf, -1)]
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
        return squares[order], sure[order], stud[order], socket[order]
