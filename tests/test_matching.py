import numpy as np
import pytest
from puzzles import make_puzzle

from solver import kernels
from solver.match import MatchGraph
from solver.settings import Settings
from solver.shapes import SOCKET, STUD


@pytest.fixture(scope="module")
def puzzle():
    shapes, cells = make_puzzle(9, 12, seed=11, noise=0.8)
    return shapes.edges, cells


def true_joints(edges, cells, graph):
    """The cheapest legal joint between each pair of true neighbours."""
    where = {spot: p for p, spot in enumerate(cells)}
    found = []
    for (r, c), p in where.items():
        for near in ((r + 1, c), (r, c + 1)):
            if near in where:
                q = where[near]
                pairs = [(a, b) for a in range(4 * p, 4 * p + 4) for b in range(4 * q, 4 * q + 4)]
                _, a, b = min((graph.joint(a, b), a, b) for a, b in pairs)
                found.append((a, b) if edges.kind[a] == STUD else (b, a))
    return found


def test_pruned_dtw_search_equals_checking_everything(puzzle):
    edges, _ = puzzle
    graph = MatchGraph(edges, Settings(keep=10), "full")
    studs, sockets = (np.where(edges.kind == k)[0] for k in (STUD, SOCKET))
    pruned, few = graph.nearest_by_dtw(studs, sockets)
    everything, all_runs = graph.nearest_by_dtw(studs, sockets, prune=False)
    assert np.array_equal(pruned, everything)
    assert few < 0.5 * all_runs


def test_dtw_gives_up_only_when_the_limit_is_passed(puzzle):
    edges, _ = puzzle
    a, b = edges.centred[0], edges.centred[1]
    total = kernels.dtw(a, b, 5, 1e18)
    assert kernels.dtw(a, b, 5, total * 1.001) == pytest.approx(total)
    assert kernels.dtw(a, b, 5, total * 0.2) > total


def test_dtw_matches_a_plain_implementation(puzzle):
    edges, _ = puzzle
    p, q, band = edges.centred[2][::4], edges.centred[7][::4], 4
    n = len(p)
    table = np.full((n + 1, n + 1), np.inf)
    table[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            step = ((p[i - 1] - q[j - 1]) ** 2).sum()
            table[i, j] = step + min(table[i - 1, j - 1], table[i - 1, j], table[i, j - 1])
    assert kernels.dtw(p.copy(), q.copy(), band, 1e18) == pytest.approx(table[n, n])


def test_large_puzzle_search_keeps_the_true_joints(puzzle):
    edges, cells = puzzle
    full = MatchGraph(edges, Settings(), "full")
    fast = MatchGraph(edges, Settings(), "fast")
    joints = true_joints(edges, cells, full)
    kept = sum(joint in fast.cost for joint in joints)
    listed = sum(joint in full.cost for joint in joints)
    assert len(joints) == 195
    assert kept >= listed - 1
    assert fast.stats["scored_pairs"] < full.stats["scored_pairs"]


def test_score_does_not_depend_on_rotation(puzzle):
    edges, _ = puzzle
    stud = int(np.where(edges.kind == STUD)[0][0])
    socket = int(np.where(edges.kind == SOCKET)[0][0])
    p, q = edges.centred[stud], edges.centred[socket]
    c, s = np.cos(2.0), np.sin(2.0)
    turned = q @ np.array([[c, -s], [s, c]]).T
    plain = kernels.closest_point_cost(p, q, 4, 20)
    assert kernels.closest_point_cost(p, turned, 4, 20) == pytest.approx(plain, rel=1e-6)
