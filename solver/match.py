"""Stage 5: score stud/socket pairs and keep the good ones as a sparse graph.

Small puzzles score every pair whose lengths are close. Large ones first use DTW to
pick each edge's nearest candidates, so the slower closest-point score only runs on
a fixed number of pairs per edge.
"""

import numpy as np

from . import kernels
from .settings import Settings
from .shapes import SOCKET, STUD, Edges


class MatchGraph:
    """Edges of pieces are nodes; candidate joints are links with a cost in pixels."""

    def __init__(self, edges: Edges, settings: Settings, mode="auto"):
        self.edges = edges
        self.settings = settings
        self.kind = edges.kind.tolist()
        self.length = edges.length.tolist()
        self.cost = {}  # (stud, socket) -> cost
        self.blocked = set()  # (stud, socket) pairs that repair has ruled out
        self.stats = {}

        first, second = self._pairs(mode)
        costs = kernels.closest_point_costs(
            edges.centred, first, second, settings.icp_rounds, settings.icp_window
        )
        self._store(first, second, costs)
        self.stats["scored_pairs"] = len(first)

    # ------------------------------------------------------------- candidates

    def _close_lengths(self, mine, others):
        """Candidates of similar length: others[start[k]:stop[k]] for mine[k]."""
        length = self.edges.length
        others = others[np.argsort(length[others], kind="stable")]
        limit = self.settings.length_limit
        start = np.searchsorted(length[others], length[mine] - limit, "left")
        stop = np.searchsorted(length[others], length[mine] + limit, "right")
        return others, start, stop

    def _pairs(self, mode):
        studs = np.where(self.edges.kind == STUD)[0]
        sockets = np.where(self.edges.kind == SOCKET)[0]
        others, start, stop = self._close_lengths(studs, sockets)
        total = int((stop - start).sum())
        self.stats["all_pairs"] = len(studs) * len(sockets)
        self.stats["close_length_pairs"] = total
        if mode == "auto":
            mode = "full" if total <= self.settings.full_search_limit else "fast"
        self.stats["mode"] = mode
        if mode == "full":
            first = np.repeat(studs, stop - start)
            parts = [others[a:b] for a, b in zip(start, stop)]
            return first, np.concatenate(parts) if parts else first

        stud_side, runs_a = self.nearest_by_dtw(studs, sockets)
        socket_side, runs_b = self.nearest_by_dtw(sockets, studs)
        self.stats["dtw_runs"] = runs_a + runs_b
        pairs = np.r_[stud_side, socket_side[:, ::-1]]
        pairs = np.unique(pairs, axis=0)
        return pairs[:, 0].copy(), pairs[:, 1].copy()

    def nearest_by_dtw(self, mine, others, prune=True):
        """(pairs, DTW runs): each edge of `mine` with its nearest `others`."""
        s = self.settings
        others, start, stop = self._close_lengths(mine, others)
        boxes = kernels.envelopes(self.edges.centred, s.dtw_band)
        who, _, runs = kernels.dtw_nearest(
            self.edges.centred, boxes, mine, others, start, stop, s.dtw_band, s.keep, prune
        )
        row, slot = np.where(who >= 0)
        return np.c_[mine[row], who[row, slot]], int(runs.sum())

    # ------------------------------------------------------------------ links

    def _store(self, first, second, costs):
        order = np.lexsort((second, first, costs))
        near = {}
        keep = self.settings.keep
        for a, b, c in zip(first[order].tolist(), second[order].tolist(), costs[order].tolist()):
            self.cost[a, b] = c
            for x, y in ((a, b), (b, a)):
                row = near.setdefault(x, [])
                if len(row) < keep:
                    row.append((c, y))
        self.near = near
        best = [row[0][0] for row in near.values()]
        self.typical = float(np.median(best)) if best else 1.0
        self.poor = self.settings.poor_factor * self.typical

    def override(self, a, b, cost):
        """Replace one score. Used by tests to plant mistakes."""
        items = dict(self.cost)
        items[(a, b) if self.kind[a] == STUD else (b, a)] = cost
        keys = np.array(list(items))
        typical, poor = self.typical, self.poor
        self.cost = {}
        self._store(keys[:, 0], keys[:, 1], np.array(list(items.values())))
        self.typical, self.poor = typical, poor

    def joint(self, a, b):
        """Cost of joining edges a and b; infinite if they cannot meet."""
        if self.kind[a] == SOCKET:
            a, b = b, a
        if self.kind[a] != STUD or self.kind[b] != SOCKET or a // 4 == b // 4:
            return np.inf
        if (a, b) in self.blocked:
            return np.inf
        c = self.cost.get((a, b))
        if c is None:
            s = self.settings
            if abs(self.length[a] - self.length[b]) > s.length_refuse:
                return np.inf
            c = float(
                kernels.closest_point_cost(
                    self.edges.centred[a], self.edges.centred[b], s.icp_rounds, s.icp_window
                )
            )
            self.cost[a, b] = c
        return c

    def known(self, a, b):
        """The joint's cost if it needs no new scoring, otherwise None."""
        link = (a, b) if self.kind[a] == STUD else (b, a)
        if link in self.cost and link not in self.blocked:
            return self.cost[link]
        if (
            self.kind[link[0]] != STUD
            or self.kind[link[1]] != SOCKET
            or link in self.blocked
            or a // 4 == b // 4
            or abs(self.length[a] - self.length[b]) > self.settings.length_refuse
        ):
            return np.inf
        return None

    def score_all(self, pairs):
        """Score many pairs at once, so that joint() finds them ready."""
        links = {(a, b) if self.kind[a] == STUD else (b, a) for a, b in pairs}
        links = sorted(links - self.cost.keys())
        if links:
            s = self.settings
            first, second = np.array(links).T
            costs = kernels.closest_point_costs(
                self.edges.centred, first.copy(), second.copy(), s.icp_rounds, s.icp_window
            )
            self.cost.update(zip(links, costs.tolist()))

    def options(self, edge):
        """[(cost, partner)] for an edge, best first, without blocked pairs."""
        row = self.near.get(edge, [])
        if not self.blocked:
            return row
        if self.kind[edge] == STUD:
            return [(c, o) for c, o in row if (edge, o) not in self.blocked]
        return [(c, o) for c, o in row if (o, edge) not in self.blocked]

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
        partner, found = {}, []
        for a in self.near:
            if self.kind[a] != STUD:
                continue
            mine = self.options(a)
            if not mine or mine[0][0] > self.poor:
                continue
            b = mine[0][1]
            back = self.options(b)
            if back and back[0][1] == a:
                partner[a], partner[b] = b, a
        for a, b in partner.items():
            if self.kind[a] == STUD:
                squares = self._squares(partner, a, b) if self.settings.use_squares else 0
                found.append((squares, self.confidence(a, b), a, b))
        found.sort(key=lambda t: (-t[0], -t[1], t[2]))
        return found

    @staticmethod
    def _squares(partner, a, b):
        def beside(edge, step):
            return edge // 4 * 4 + (edge + step) % 4

        count = 0
        for step in (1, -1):
            # c sits next to a's piece and d next to b's, on the same side of the joint
            c = partner.get(beside(a, step))
            d = partner.get(beside(b, -step))
            if c is not None and d is not None:
                count += partner.get(beside(c, step)) == beside(d, -step)
        return count
