from dataclasses import replace

import cupy as cp
import numpy as np
import pytest
from puzzles import make_puzzle
from synthetic import share_correct

from solver import assemble
from solver.assemble import grid_size
from solver.board import Board, spin
from solver.match import MatchGraph
from solver.settings import Settings
from solver.shapes import FLAT, STUD, join


def solve(shapes, settings=Settings()):
    return assemble.solve(MatchGraph(shapes.edges, settings))


def assert_solved(solution, cells):
    assert solution.complete and share_correct(solution.joints, cells) == 1


def plant(graph, cells, count, seed):
    """Give `count` false joints a near-perfect score."""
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
    graph = MatchGraph(shapes.edges, replace(Settings(), use_squares=False, min_confidence=1e9))
    found = assemble.attempt(graph, (9, 12, 0))
    assert found.grown == 1 and found.complete
    assert share_correct(found.board.joints(found.base), cells) == 1


def test_many_leftovers_go_to_the_beam_instead():
    shapes, cells = make_puzzle(9, 12, seed=2, noise=0.8)
    solution = solve(shapes, replace(Settings(), use_squares=False, min_confidence=1e9))
    assert solution.method == "beam"
    assert_solved(solution, cells)


@pytest.mark.parametrize("seed, noise, count", [(2, 0.4, 4), (7, 1.0, 5), (3, 1.0, 8)])
def test_planted_false_joints_do_not_mislead(seed, noise, count):
    shapes, cells = make_puzzle(9, 12, seed=seed, noise=noise)
    graph = MatchGraph(shapes.edges, Settings())
    plant(graph, cells, count, seed)
    assert_solved(assemble.solve(graph), cells)


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_repair_alone_bans_only_false_joints(monkeypatch, seed):
    shapes, cells = make_puzzle(9, 12, seed=seed, noise=0.4)
    # switch off the square check and the beam, which would otherwise step in first
    graph = MatchGraph(shapes.edges, replace(Settings(), use_squares=False))
    planted = plant(graph, cells, 6, seed)
    monkeypatch.setattr(assemble, "beam", lambda *a, **k: {})
    solution = assemble.solve(graph)
    assert solution.method == "repair"
    assert_solved(solution, cells)
    assert graph.blocked and graph.blocked <= set(planted)


def test_running_out_of_gpu_memory_keeps_the_partial_result(monkeypatch):
    def full(*args):
        raise cp.cuda.memory.OutOfMemoryError(0, 0, 0)

    shapes, cells = make_puzzle(9, 12, seed=2, noise=0.8)
    # growing alone gets nowhere here, so everything depends on what follows the beam
    graph = MatchGraph(shapes.edges, replace(Settings(), use_squares=False, min_confidence=1e9))
    monkeypatch.setattr(assemble, "beam", full)
    solution = assemble.solve(graph)
    assert solution.method == "grow + fill"
    assert_solved(solution, cells)


@pytest.mark.parametrize("rows, cols", [(9, 12), (12, 9)])
@pytest.mark.parametrize("width", [200, 5000])
def test_beam_alone_can_solve_it(rows, cols, width):
    shapes, cells = make_puzzle(9, 12, seed=6, noise=1.0)
    graph = MatchGraph(shapes.edges, Settings())
    spots = assemble.beam(graph, rows, cols, 0, width)
    assert len(spots) == 108
    assert share_correct(assemble.joints_of(graph, spots), cells) == 1


def plain_beam(graph, rows, cols, missing):
    """(cells filled, lowest cost) of a beam search that never drops a partial grid."""
    flat = [k == FLAT for k in graph.kind]
    side = lambda up, d: up // 4 * 4 + (up + d) % 4
    states, filled = {(frozenset(), (None,) * cols, None, 0): 0.0}, (0, 0.0)
    for cell in range(rows * cols):
        r, c = divmod(cell, cols)
        border = r == 0, c == cols - 1, r == rows - 1, c == 0
        fits = [e for e in range(len(flat)) if tuple(flat[side(e, d)] for d in range(4)) == border]
        after = {}
        for (used, below, right, holes), cost in states.items():
            up, left = below[c], right if c else None
            near = {partner for _, partner in graph.options(up)} if up is not None else set()
            near |= {side(partner, 1) for _, partner in graph.options(left)} if left is not None else set()
            found = [(cost + graph.poor, None)] if holes < missing else []
            for e in fits if up is None and left is None else set(fits) & near:
                add = graph.joint(up, e) if up is not None else 0
                add += graph.joint(left, side(e, 3)) if left is not None else 0
                if e // 4 not in used and add <= 2 * graph.poor:
                    found.append((cost + add, e))
            for total, e in found:
                empty = e is None
                open_below = below[:c] + (None if empty else side(e, 2),) + below[c + 1 :]
                key = used if empty else used | {e // 4}, open_below, None if empty else side(e, 1), holes + empty
                after[key] = min(total, after.get(key, np.inf))
        if not after:
            break
        states, filled = after, (cell + 1, min(after.values()))
    return filled


@pytest.mark.parametrize("seed, noise, missing", [(0, 1.5, 0), (1, 2.5, 0), (2, 2.5, 0), (3, 1.0, 1), (4, 2.0, 1)])
def test_wide_beam_finds_the_cheapest_grid(seed, noise, missing):
    shapes, _ = make_puzzle(3, 4, seed=seed, noise=noise)
    if missing:
        shapes = shapes.without(5)
    # accept poor joints, so that many wrong grids compete with the true one
    graph = MatchGraph(shapes.edges, replace(Settings(), poor_factor=8.0))
    graph.score_everything()
    spots = assemble.beam(graph, 4, 3, missing, 60_000)
    filled, cost = plain_beam(graph, 4, 3, missing)
    found = sum(cost for *_, cost in assemble.joints_of(graph, spots))
    assert filled == 12 and len(spots) == 12 - missing
    assert found + missing * graph.poor == pytest.approx(cost, rel=1e-5)


@pytest.mark.parametrize("lost", [(0, 0), (0, 5), (4, 6)], ids=["corner", "border", "interior"])
def test_a_lost_piece_leaves_one_hole(lost):
    shapes, cells = make_puzzle(9, 12, seed=4)
    gone = cells.index(lost)
    solution = solve(shapes.without(gone))
    assert solution.complete and solution.missing == 1
    assert share_correct(solution.joints, cells[:gone] + cells[gone + 1 :]) == 1


@pytest.mark.parametrize("lost", [(0, 0), (0, 5), (4, 6)], ids=["corner", "border", "interior"])
def test_the_beam_can_leave_a_hole(lost):
    shapes, cells = make_puzzle(9, 12, seed=4)
    gone = cells.index(lost)
    graph = MatchGraph(shapes.without(gone).edges, Settings())
    graph.score_everything()
    spots = assemble.beam(graph, 12, 9, 1, 4000)
    assert len(spots) == 107
    assert share_correct(assemble.joints_of(graph, spots), cells[:gone] + cells[gone + 1 :]) == 1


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


@pytest.mark.parametrize("noise, method", [(1.0, None), (1.6, "beam")])
def test_a_large_puzzle_uses_the_fast_search_and_is_solved(noise, method):
    shapes, cells = make_puzzle(20, 25, seed=1, noise=noise)
    graph = MatchGraph(shapes.edges, Settings())
    assert graph.stats["mode"] == "fast"
    solution = assemble.solve(graph)
    assert method in (None, solution.method)
    assert_solved(solution, cells)
