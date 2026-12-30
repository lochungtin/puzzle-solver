"""Stage 5 on the GPU: fills in the cost table of a MatchGraph."""

import cupy as cp
import numpy as np

from .kernels import groups, kernels

BATCH = 400_000  # pairs per launch: about 40 ms, so the desktop stays responsive


class Scores:
    """`table` is the graph's cost table on the GPU. The graph's own copy is kept up to date."""

    def __init__(self, graph):
        self.settings, self.cost = graph.settings, graph.cost
        self.run = kernels(graph.settings)
        self.first, self.stop, self.offset = graph.first, graph.stop, graph.offset
        centred = graph.edges.centred
        self.studs, self.sockets = (cp.asarray(centred[e], np.float32) for e in (graph.studs, graph.sockets))
        self._where = cp.asarray(self.offset, np.int32), cp.asarray(self.first, np.int32)
        self._close = [[cp.asarray(x, np.int32) for x in runs] for runs in graph.close]
        self.table = cp.asarray(self.cost)

    def score(self, at):
        """Work out the costs at some table positions."""
        pairs = cp.asarray(at, np.uint32)
        self._launch(pairs)
        if len(at) > len(self.cost) // 100:
            self.table.get(out=self.cost)  # copying everything beats picking out so many
        else:
            self.cost[at] = self.table[pairs].get()

    def _launch(self, pairs):
        for start in range(0, len(pairs), BATCH):
            part = pairs[start : start + BATCH]
            self.run.closest_point(
                len(part), self.settings.curve_points, self.studs, self.sockets, part, *self._where, len(self.studs),
                self.table,
            )  # fmt: skip

    def ask(self, s, k):
        """Score stud s with socket k, and everything else that either of them may meet. The next
        questions are likely to be about the same two edges, and a large launch costs no more
        than a small one."""
        rows = np.arange(np.searchsorted(self.stop, k, "right"), np.searchsorted(self.first, k, "right"))
        at = np.r_[self.offset[s] : self.offset[s + 1], self.offset[rows] + k - self.first[rows]]
        self.score(np.unique(at[np.isnan(self.cost[at])]))

    def complete(self):
        """Score every pair that has no cost yet."""
        missing = cp.flatnonzero(cp.isnan(self.table)).astype(np.uint32)
        if len(missing):
            self._launch(missing)
            self.table.get(out=self.cost)

    def warp_totals(self):
        """The DTW total of every pair of close length, laid out like the cost table."""
        totals = cp.full(len(self.table), cp.inf, np.float32)
        self.run.warp_costs(
            groups(len(self.sockets), 32), 256, self.studs, self.sockets, *self._where, *self._close[0],
            len(self.studs), len(self.sockets), totals,
        )  # fmt: skip
        return totals

    def nearest(self, by_socket, costs=None):
        """(costs, partners) of the best `keep` partners of every stud or socket, going by
        the cost table or by another table laid out like it."""
        costs = self.table if costs is None else cp.asarray(costs)
        low, high = self._close[by_socket]
        keep, count = self.settings.keep, len(low)
        best, who = cp.empty((count, keep), np.float32), cp.empty((count, keep), np.int32)
        self.run.nearest(count, 256, costs, *self._where, low, high, by_socket, keep, best, who)
        return best.get(), who.get()
