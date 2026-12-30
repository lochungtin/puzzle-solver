"""Stage 5, checked against plain implementations that run on the CPU."""

from dataclasses import replace

import cupy as cp
import numpy as np
import pytest
from puzzles import make_puzzle, without

from solver.match import MatchGraph
from solver.settings import Settings
from solver.shapes import STUD


@pytest.fixture(scope="module")
def puzzle():
    shapes, cells = make_puzzle(9, 12, seed=11, noise=0.8)
    return shapes.edges, cells


def fit(p, q):
    """Rotation and shift that best move points p onto points q."""
    a, b = p - p.mean(0), q - q.mean(0)
    angle = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, -s], [s, c]])
    return turn, q.mean(0) - turn @ p.mean(0)


def plain_closest(a, path, window):
    """For every point of a, the closest place on the path near the same index."""
    found = np.empty_like(a)
    for i, point in enumerate(a):
        near = slice(max(0, i - window), min(len(path) - 1, i + window))
        start, step = path[:-1][near], np.diff(path, axis=0)[near]
        t = np.clip(((point - start) * step).sum(1) / (step**2).sum(1), 0, 1)
        places = start + t[:, None] * step
        found[i] = places[((point - places) ** 2).sum(1).argmin()]
    return found


def plain_score(p, q, rounds, window):
    turn, _ = fit(p, q)
    a = p @ turn.T
    for _ in range(rounds):
        to_q, to_a = plain_closest(a, q, window), plain_closest(q, a, window)
        turn, shift = fit(np.r_[a, to_a], np.r_[to_q, q])
        a = a @ turn.T + shift
    gaps = np.r_[a - plain_closest(a, q, window), q - plain_closest(q, a, window)]
    return np.sqrt((gaps**2).sum(1).mean())


def plain_dtw(p, q, band):
    turn, _ = fit(p, q)
    p, n = p @ turn.T, len(p)
    table = np.full((n + 1, n + 1), np.inf)
    table[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            step = ((p[i - 1] - q[j - 1]) ** 2).sum()
            table[i, j] = step + min(table[i - 1, j - 1], table[i - 1, j], table[i, j - 1])
    return table[n, n]


def pairs_of(graph, count, limit, seed=0):
    """Random (stud, socket, table position) triples whose lengths are close."""
    rng, found = np.random.default_rng(seed), []
    while len(found) < count:
        a, b = int(rng.choice(graph.studs)), int(rng.choice(graph.sockets))
        if abs(graph.edges.length[a] - graph.edges.length[b]) < limit:
            found.append((a, b, graph.place(a, b)))
    return found


@pytest.mark.parametrize("settings", [Settings(), replace(Settings(), icp_rounds=2, icp_window=9, curve_points=64)])
def test_scores_match_a_plain_implementation(settings):
    edges = make_puzzle(5, 6, seed=2, noise=0.8, settings=settings)[0].edges
    graph, curve = MatchGraph(edges, settings), edges.centred.get().astype(float)
    for a, b, at in pairs_of(graph, 40, settings.length_limit):
        plain = plain_score(curve[a], curve[b], settings.icp_rounds, settings.icp_window)
        assert graph.cost[at] == pytest.approx(plain, abs=2e-3)


@pytest.mark.parametrize("band", [3, 6])
def test_dtw_matches_a_plain_implementation(puzzle, band):
    edges, _ = puzzle
    settings = replace(Settings(), dtw_band=band)
    graph, curve = MatchGraph(edges, settings), edges.centred.get().astype(float)
    totals = graph.warp_totals().get()
    for a, b, at in pairs_of(graph, 25, settings.length_limit):
        assert totals[at] == pytest.approx(plain_dtw(curve[a], curve[b], band), rel=1e-4)


@pytest.mark.parametrize("keep", [5, 32, 200])
def test_nearest_partners_match_a_full_sort(puzzle, keep):
    edges, _ = puzzle
    graph = MatchGraph(edges, replace(Settings(), keep=keep))
    length = edges.length
    # few distinct values, so that ties are common
    values = np.random.default_rng(1).integers(1, 400, len(graph.table)).astype(np.float32) / 7
    for by_socket, (mine, others) in enumerate(((graph.studs, graph.sockets), (graph.sockets, graph.studs))):
        cost, who = (x.get() for x in graph.nearest(cp.asarray(values), by_socket))
        for row, edge in enumerate(mine.tolist()):
            near = [o for o in others.tolist() if abs(length[o] - length[edge]) <= 10]
            full = np.sort([values[graph.place(*graph.link(edge, o))] for o in near])[:keep]
            assert np.array_equal(cost[row, : len(full)], full)
            assert (who[row, len(full) :] == -1).all()
            assert len(set(who[row, : len(full)].tolist())) == len(full)


def true_joints(edges, cells, graph):
    """The cheapest legal joint between each pair of true neighbours."""
    where = {spot: p for p, spot in enumerate(cells)}
    found = []
    for (r, c), p in where.items():
        for near in ((r + 1, c), (r, c + 1)):
            if near in where:
                q = where[near]
                pairs = [(a, b) for a in range(4 * p, 4 * p + 4) for b in range(4 * q, 4 * q + 4)]
                found.append(graph.link(*min(pairs, key=lambda pair: graph.joint(*pair))))
    return found


def test_large_puzzle_search_keeps_the_true_joints(puzzle):
    edges, cells = puzzle
    full, fast = MatchGraph(edges, Settings(), "full"), MatchGraph(edges, Settings(), "fast")
    scored = [{(a, b) for a in graph.studs.tolist() for c, b in graph.options(a)} for graph in (full, fast)]
    kept = [~np.isnan(graph.cost) for graph in (full, fast)]
    joints = true_joints(edges, cells, full)
    assert len(joints) == 195
    in_full, in_fast = (sum(bool(k[full.place(*joint)]) for joint in joints) for k in kept)
    assert in_fast >= in_full - 1
    assert fast.stats["scored_pairs"] < full.stats["scored_pairs"]
    assert sum(joint in scored[1] for joint in joints) >= in_full - 1


def test_scores_do_not_depend_on_rotation(puzzle):
    edges, _ = puzzle
    angle = np.random.default_rng(0).uniform(0, 2 * np.pi, len(edges.kind))
    c, s = cp.asarray(np.cos(angle), np.float32)[:, None], cp.asarray(np.sin(angle), np.float32)[:, None]
    x, y = edges.centred[..., 0], edges.centred[..., 1]
    turned = replace(edges, centred=cp.stack([c * x - s * y, s * x + c * y], -1))
    a, b = MatchGraph(edges, Settings()).cost, MatchGraph(turned, Settings()).cost
    known = ~np.isnan(a)
    assert np.array_equal(known, ~np.isnan(b))
    assert np.abs(a - b)[known].max() < 0.01


def test_scoring_on_demand_equals_scoring_everything(puzzle):
    edges, _ = puzzle
    settings = replace(Settings(), full_search_limit=0, keep=4)
    graph, complete = MatchGraph(edges, settings), MatchGraph(edges, settings)
    complete.score_everything()
    assert not np.isnan(complete.cost).any()
    asked = pairs_of(graph, 60, settings.length_refuse)
    assert any(np.isnan(graph.cost[at]) for _, _, at in asked)
    for a, b, at in asked:
        same_piece = a // 4 == b // 4
        want = np.inf if same_piece else complete.cost[at]
        assert graph.joint(a, b) == graph.joint(b, a) == pytest.approx(want, abs=1e-5)
    stud, other = graph.studs[:2].tolist()
    assert graph.joint(stud, other) == np.inf  # two studs never join


def plain_mutual_best(graph):
    """mutual_best(), one edge at a time."""

    def beside(edge, step):
        return edge // 4 * 4 + (edge + step) % 4

    def rival(edge, partner):
        return next((cost for cost, other in graph.options(edge) if other != partner), graph.poor)

    partner, found = {}, []
    for a in graph.studs.tolist():
        mine = graph.options(a)
        if mine and mine[0][0] <= graph.poor:
            b = mine[0][1]
            if graph.options(b)[0][1] == a:
                partner[a], partner[b] = b, a
    for a, b in partner.items():
        if graph.kind[a] == STUD:
            squares = 0
            for step in (1, -1):
                c, d = partner.get(beside(a, step)), partner.get(beside(b, -step))
                if c is not None and d is not None:
                    squares += partner.get(beside(c, step)) == beside(d, -step)
            found.append((squares, a, b, min(rival(a, b), rival(b, a)) / max(graph.joint(a, b), 1e-9)))
    return sorted(found, key=lambda t: (-t[0], -t[3], t[1]))


def test_mutual_best_matches_a_plain_implementation(puzzle):
    edges, _ = puzzle
    graph, rng = MatchGraph(edges, Settings()), np.random.default_rng(4)
    for banned in (0, 1, 30):
        best = [(a, graph.options(a)[0][1]) for a in rng.choice(graph.studs, banned, replace=False).tolist()]
        squares, sure, stud, socket = (x.tolist() for x in graph.mutual_best(set(best)))
        plain = plain_mutual_best(without(graph, best))
        assert list(zip(squares, stud, socket)) == [t[:3] for t in plain]
        assert sure == pytest.approx([t[3] for t in plain], rel=1e-5)
