from dataclasses import replace

import numpy as np
import pytest
from synthetic import make_puzzle, share_correct

from solver import assemble
from solver.board import Board, spin
from solver.edges import FLAT, SOCKET, STUD, grid_size, make_edges
from solver.match import MatchGraph
from solver.settings import Settings


def plant(graph, truth, count, seed):
    """Give `count` false joints a near-perfect score."""
    rng = np.random.default_rng(seed)
    kind = graph.edges.kind
    studs, sockets = np.where(kind == STUD)[0], np.where(kind == SOCKET)[0]
    planted = []
    while len(planted) < count:
        a, b = int(rng.choice(studs)), int(rng.choice(sockets))
        (r, c), (r2, c2) = truth[a // 4], truth[b // 4]
        if abs(r - r2) + abs(c - c2) > 1:
            graph.override(a, b, 0.05 + 0.01 * len(planted))
            planted.append((a, b))
    return planted


@pytest.mark.parametrize(
    "pieces, flat, want",
    [
        (108, 42, (9, 12, 0)),
        (107, 42, (9, 12, 1)),  # an interior piece lost
        (107, 41, (9, 12, 1)),  # a border piece lost
        (107, 40, (9, 12, 1)),  # a corner lost
        (500, 90, (20, 25, 0)),
        (4, 8, (2, 2, 0)),
    ],
)
def test_grid_size_comes_from_the_counts(pieces, flat, want):
    assert grid_size(pieces, flat) == want


def test_spin_turns_up_into_right():
    assert spin(-1, 0, 1) == (0, 1)
    assert spin(*spin(2, 5, 1), 3) == (2, 5)


def test_growing_alone_solves_a_clean_puzzle():
    _, edges, truth = make_puzzle(9, 12, seed=1)
    solution = assemble.solve(MatchGraph(edges, Settings()))
    assert solution.method == "grow"
    assert solution.complete and share_correct(solution, truth) == 1


def test_gap_filling_alone_can_solve_it():
    _, edges, truth = make_puzzle(9, 12, seed=2, noise=0.8)
    # no match is trusted by itself, so growing is left with single pieces
    settings = replace(Settings(), use_squares=False, min_confidence=1e9)
    solution = assemble.solve(MatchGraph(edges, settings))
    assert solution.log["largest_cluster_after_growing"] == 1
    assert solution.method == "grow + fill"
    assert solution.complete and share_correct(solution, truth) == 1


@pytest.mark.parametrize("seed, noise, count", [(2, 0.4, 4), (7, 1.0, 5), (3, 1.0, 8)])
def test_planted_false_joints_do_not_mislead(seed, noise, count):
    _, edges, truth = make_puzzle(9, 12, seed=seed, noise=noise)
    graph = MatchGraph(edges, Settings())
    plant(graph, truth, count, seed)
    solution = assemble.solve(graph)
    assert solution.complete and share_correct(solution, truth) == 1


def test_repair_alone_finds_exactly_the_false_joints(monkeypatch):
    _, edges, truth = make_puzzle(9, 12, seed=2, noise=0.4)
    # switch off the square check and the beam, which would otherwise step in first
    graph = MatchGraph(edges, replace(Settings(), use_squares=False))
    planted = plant(graph, truth, 4, seed=2)
    monkeypatch.setattr(assemble, "beam", lambda *a, **k: {})
    solution = assemble.solve(graph)
    assert solution.method == "repair"
    assert solution.complete and share_correct(solution, truth) == 1
    assert graph.blocked == set(planted)


@pytest.mark.parametrize("thorough", [False, True])
def test_beam_alone_can_solve_it(thorough):
    _, edges, truth = make_puzzle(9, 12, seed=6, noise=1.0)
    graph = MatchGraph(edges, Settings())
    spots = assemble.beam(graph, 9, 12, thorough=thorough)
    assert len(spots) == 108
    same = {p: (r, c) for p, (r, c, _) in spots.items()}
    flipped = {p: (8 - r, 11 - c) for p, (r, c) in same.items()}
    assert truth in (same, flipped)


@pytest.mark.parametrize("lost", [(0, 0), (0, 5), (4, 6)], ids=["corner", "border", "interior"])
def test_a_lost_piece_leaves_one_hole(lost):
    pieces, _, truth = make_puzzle(9, 12, seed=4)
    gone = next(p for p, spot in truth.items() if spot == lost)
    left = [p for i, p in enumerate(pieces) if i != gone]
    graph = MatchGraph(make_edges(left, Settings()), Settings())
    solution = assemble.solve(graph)
    assert solution.complete and solution.missing == 1
    truth = {i: truth[int(p.name)] for i, p in enumerate(left)}
    assert share_correct(solution, truth) == 1


def test_a_foreign_piece_is_reported_not_forced_in():
    pieces, _, truth = make_puzzle(6, 8, seed=5)
    others, _, _ = make_puzzle(6, 8, seed=99)
    interior = next(p for p, spot in truth.items() if spot == (3, 3))

    def kinds(piece):
        return make_edges([piece], Settings()).kind

    studs = (kinds(pieces[interior]) == STUD).sum()
    swap = next(o for o in others if FLAT not in kinds(o) and (kinds(o) == STUD).sum() == studs)
    pieces[interior] = swap
    solution = assemble.solve(MatchGraph(make_edges(pieces, Settings()), Settings()))
    assert solution.unplaced == [interior]
    assert not solution.complete


def test_border_rules():
    _, edges, truth = make_puzzle(3, 4, seed=3)
    graph = MatchGraph(edges, Settings())
    corner = next(p for p, spot in truth.items() if spot == (0, 0))
    middle = next(p for p, spot in truth.items() if spot == (1, 1))
    board = Board(graph, 3, 4)
    base = board.group[corner]
    outside = next(d for d in range(4) if board.flat_facing(corner, d))
    step = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}[outside]
    costs, clash = board.check(base, [(middle, *step, 0)])
    assert costs is None and clash is not None  # nothing may sit beyond a flat side


def test_a_large_puzzle_uses_the_fast_search_and_is_solved():
    _, edges, truth = make_puzzle(20, 25, seed=1, noise=1.0)
    graph = MatchGraph(edges, Settings())
    assert graph.stats["mode"] == "fast"
    solution = assemble.solve(graph)
    assert solution.complete and share_correct(solution, truth) == 1
