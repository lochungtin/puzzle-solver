"""Made-up puzzles, taken straight from outlines to shapes without any photos."""

import copy

import cupy as cp
import numpy as np
from synthetic import cut

from solver.settings import Settings
from solver.shapes import measure


def shapes_of(outlines, settings=Settings()):
    length = np.array([len(outline) for outline in outlines], np.int32)
    start = np.cumsum(length) - length
    points = cp.asarray(np.concatenate(outlines), np.float32)
    names = [str(i) for i in range(len(outlines))]
    return measure(names, points, cp.asarray(start, np.int32), cp.asarray(length), settings)


def make_puzzle(rows, cols, seed=0, noise=0.4, settings=Settings()):
    """(shapes, cells): the pieces, shuffled and turned, and the true (row, col) of each."""
    outlines, cells = cut(rows, cols, seed, noise)
    return shapes_of(outlines, settings), cells


def plant(graph, cells, count, seed):
    """Give `count` false joints a near-perfect score. Returns them as (stud, socket) pairs."""
    rng, planted = np.random.default_rng(seed), []
    typical, poor = graph.typical, graph.poor
    while len(planted) < count:
        a, b = int(rng.choice(graph.studs)), int(rng.choice(graph.sockets))
        (r, c), (r2, c2) = cells[a // 4], cells[b // 4]
        if abs(r - r2) + abs(c - c2) > 1 and abs(graph.edges.length[a] - graph.edges.length[b]) < 10:
            graph.table[graph.place(a, b)] = 0.05 + 0.01 * len(planted)
            planted.append((a, b))
    graph.cost = graph.table.get()
    graph._store()
    assert (graph.typical, graph.poor) == (typical, poor)
    return planted


def without(graph, banned):
    """A copy of the graph in which some joints were never scored."""
    other = copy.copy(graph)
    other.cost, other.near, other.near_cost = graph.cost.copy(), graph.near.copy(), graph.near_cost.copy()
    other._lists = {}
    for a, b in banned:
        other.cost[graph.place(a, b)] = np.inf
        for edge, partner in ((a, b), (b, a)):
            stay = other.near[edge] != partner
            gone = int((~stay).sum())
            other.near[edge] = np.append(other.near[edge][stay], [-1] * gone)
            other.near_cost[edge] = np.append(other.near_cost[edge][stay], [np.inf] * gone)
    return other
