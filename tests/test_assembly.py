from dataclasses import replace

import numpy as np
import pytest
from puzzles import make_puzzle
from synthetic import share_correct

from solver import assemble
from solver.assemble import grid_size
from solver.board import Board, spin
from solver.match import MatchGraph
from solver.settings import Settings
from solver.shapes import FLAT, SOCKET, STUD, join


def solve(shapes, settings=Settings()):
    return assemble.solve(MatchGraph(shapes.edges, settings))


def assert_solved(solution, cells):
    assert solution.complete and share_correct(solution.joints, cells) == 1


def plant(graph, cells, count, seed):
    """Give `count` false joints a near-perfect score."""
    rng = np.random.default_rng(seed)
    kind = graph.edges.kind
    studs, sockets = np.where(kind == STUD)[0], np.where(kind == SOCKET)[0]
    planted = []
    while len(planted) < count:
        a, b = int(rng.choice(studs)), int(rng.choice(sockets))
        (r, c), (r2, c2) = cells[a // 4], cells[b // 4]
        if abs(r - r2) + abs(c - c2) > 1 and abs(graph.length[a] - graph.length[b]) < 10:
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
    shapes, cells = make_puzzle(9, 12, seed=1)
    solution = solve(shapes)
    assert solution.method == "grow"
    assert_solved(solution, cells)


def test_gap_filling_alone_can_solve_it():
    shapes, cells = make_puzzle(9, 12, seed=2, noise=0.8)
    # no match is trusted by itself, so growing is left with single pieces
    solution = solve(shapes, replace(Settings(), use_squares=False, min_confidence=1e9))
    assert solution.log["largest_cluster_after_growing"] == 1
    assert solution.method == "grow + fill"
    assert_solved(solution, cells)


@pytest.mark.parametrize("seed, noise, count", [(2, 0.4, 4), (7, 1.0, 5), (3, 1.0, 8)])
def test_planted_false_joints_do_not_mislead(seed, noise, count):
    shapes, cells = make_puzzle(9, 12, seed=seed, noise=noise)
    graph = MatchGraph(shapes.edges, Settings())
    plant(graph, cells, count, seed)
    assert_solved(assemble.solve(graph), cells)


@pytest.mark.parametrize("seed, count", [(0, 6), (6, 8), (14, 8)])
def test_repair_alone_bans_only_false_joints(monkeypatch, seed, count):
    shapes, cells = make_puzzle(9, 12, seed=seed, noise=0.4)
    # switch off the square check and the beam, which would otherwise step in first
    graph = MatchGraph(shapes.edges, replace(Settings(), use_squares=False))
    planted = plant(graph, cells, count, seed)
    monkeypatch.setattr(assemble, "beam", lambda *a, **k: {})
    solution = assemble.solve(graph)
    assert solution.method == "repair"
    assert_solved(solution, cells)
    assert graph.blocked and graph.blocked <= set(planted)


@pytest.mark.parametrize("rows, cols", [(9, 12), (12, 9)])
@pytest.mark.parametrize("thorough", [False, True])
def test_beam_alone_can_solve_it(rows, cols, thorough):
    shapes, cells = make_puzzle(9, 12, seed=6, noise=1.0)
    graph = MatchGraph(shapes.edges, Settings())
    spots = assemble.beam(graph, rows, cols, thorough=thorough)
    assert len(spots) == 108
    assert share_correct(assemble.joints_of(graph, spots), cells) == 1


def test_beam_fills_the_grid_along_its_short_side(monkeypatch):
    shapes, cells = make_puzzle(5, 8, seed=2, noise=0.8)
    # growing alone gets nowhere here, and filling is not given a chance
    monkeypatch.setattr(assemble.Filler, "run", lambda self: 0)
    asked, real = [], assemble.beam

    def beam(graph, rows, cols, *rest, **options):
        asked.append((rows, cols))
        return real(graph, rows, cols, *rest, **options)

    monkeypatch.setattr(assemble, "beam", beam)
    solution = solve(shapes, replace(Settings(), use_squares=False, min_confidence=1e9))
    assert solution.method == "beam" and set(asked) == {(8, 5)}
    assert_solved(solution, cells)


@pytest.mark.parametrize("lost", [(0, 0), (0, 5), (4, 6)], ids=["corner", "border", "interior"])
def test_a_lost_piece_leaves_one_hole(lost):
    shapes, cells = make_puzzle(9, 12, seed=4)
    gone = cells.index(lost)
    solution = solve(shapes.without(gone))
    assert solution.complete and solution.missing == 1
    assert share_correct(solution.joints, cells[:gone] + cells[gone + 1 :]) == 1


def test_a_foreign_piece_is_reported_not_forced_in():
    shapes, cells = make_puzzle(6, 8, seed=5)
    others, _ = make_puzzle(6, 8, seed=99)
    interior = cells.index((3, 3))
    kinds, other_kinds = shapes.edges.kind.reshape(-1, 4), others.edges.kind.reshape(-1, 4)
    studs = (kinds[interior] == STUD).sum()
    swap = next(o for o, k in enumerate(other_kinds) if FLAT not in k and (k == STUD).sum() == studs)
    rows = np.arange(48)
    rows[interior] = 48 + swap
    solution = solve(join([shapes, others], rows))
    assert solution.unplaced == [interior]
    assert not solution.complete


def test_border_rules():
    shapes, cells = make_puzzle(3, 4, seed=3)
    corner, middle = cells.index((0, 0)), cells.index((1, 1))
    board = Board(MatchGraph(shapes.edges, Settings()), 3, 4)
    outside = next(d for d in range(4) if board.flat_facing(corner, d))
    step = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}[outside]
    costs, clash = board.check(board.group[corner], [(middle, *step, 0)])
    assert costs is None and clash is not None  # nothing may sit beyond a flat side


def test_a_large_puzzle_uses_the_fast_search_and_is_solved():
    shapes, cells = make_puzzle(20, 25, seed=1, noise=1.0)
    graph = MatchGraph(shapes.edges, Settings())
    assert graph.stats["mode"] == "fast"
    assert_solved(assemble.solve(graph), cells)
