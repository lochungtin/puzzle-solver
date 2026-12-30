"""Stage 6d. repair.py is a compiled copy of growing and filling, so it must agree with the
original in assemble.py, extended here with what only repair needs."""

from collections import Counter, deque
from dataclasses import replace

import numpy as np
import pytest
from puzzles import make_puzzle, plant, without
from synthetic import share_correct

from solver import assemble
from solver.board import Board
from solver.match import MatchGraph
from solver.repair import Workshop, repair
from solver.settings import Settings
from solver.shapes import FLAT, STUD, join


class TracedBoard(Board):
    """Remembers the accepted joints, and can say which of them each clash casts doubt on."""

    def __init__(self, *args):
        super().__init__(*args)
        self.links = [{} for _ in range(self.count)]

    def try_join(self, a, b, *accept):
        apart = self.group[a // 4] is not self.group[b // 4]
        joined = super().try_join(a, b, *accept)
        if apart and joined:
            self.links[a // 4][b // 4] = self.links[b // 4][a // 4] = min(a, b), max(a, b)
        return joined

    def dissolve(self, cluster):
        for p in cluster.cells.values():
            self.links[p] = {}
        super().dissolve(cluster)

    def path(self, start, goal):
        """The accepted joints between two pieces, or [] if they are not linked."""
        came, queue = {start: None}, deque([start])
        while queue:
            p = queue.popleft()
            for q in self.links[p]:
                if q not in came:
                    came[q] = p
                    queue.append(q)
        found = []
        while goal != start and goal in came:
            found.append(self.links[goal][came[goal]])
            goal = came[goal]
        return found

    def votes(self, gaps):
        tally = Counter(joint for clash in self.conflicts for pair in clash for joint in self.path(*pair))
        stuck = set()
        for cell in gaps:
            around = self.neighbours(self.largest(), *cell)
            if len(around) >= 2 and not any(self.flat_facing(p, (d + 2) % 4) for d, p in around):
                stuck.update(p for _, p in around)
        tally.update(joint for p in stuck for joint in self.links[p].values())
        return tally


def plain_attempt(everything, dims, banned, fill):
    """(spots, score, clashes, suspects)"""
    graph = without(everything, banned)
    board = TracedBoard(graph, *dims)
    assemble.grow(board)
    base, gaps = board.largest(), ()
    for allowed in (graph, everything) if fill else ():
        if len(base.cells) < board.count:
            board.graph = allowed
            filler = assemble.Filler(board)
            filler.run()
            gaps = filler.gaps if len(base.cells) < board.count else ()
    score = sum(1 - everything.joint(a, b) / graph.poor for a, b, _ in board.joints(base))
    tally = board.votes(gaps)

    def rival(edge, partner):
        return next((cost for cost, o in graph.options(edge) if o != partner), graph.poor)

    doubt = {(a, b): min(rival(a, b), rival(b, a)) / max(graph.joint(a, b), 1e-9) for a, b in tally}
    suspects = sorted(tally, key=lambda joint: (-tally[joint], doubt[joint], joint))
    spots = {p: board.spot[p] for p in base.cells.values()}
    return spots, pytest.approx(score), len(board.conflicts), [graph.link(*s) for s in suspects]


@pytest.mark.parametrize("fill", [False, True])
@pytest.mark.parametrize(
    "seed, noise, planted, settings",
    [
        (1, 0.4, 0, Settings()),
        (2, 0.8, 6, Settings()),
        (3, 0.4, 12, replace(Settings(), use_squares=False)),
        (4, 2.0, 0, Settings()),
        (0, 2.0, 0, replace(Settings(), small_leftover=10)),
        (2, 1.0, 0, replace(Settings(), use_squares=False, min_confidence=1e9)),
        (3, 1.9, 5, replace(Settings(), keep=6)),
    ],
)
def test_attempts_match_the_plain_version(engine, seed, noise, planted, settings, fill):
    shapes, cells = make_puzzle(engine, 9, 12, seed=seed, noise=noise)
    graph = MatchGraph(shapes.edges, settings, engine)
    plant(graph, cells, planted, seed)
    graph.scores.complete()  # or plain_attempt would have to do it in several graphs
    rng = np.random.default_rng(seed)
    matches = list(zip(*(x.tolist() for x in graph.mutual_best()[2:])))
    bans = [frozenset(matches[i] for i in rng.choice(len(matches), size, replace=False)) for size in (0, 1, 3, 10)]
    for banned, found in zip(bans, Workshop(graph, 9, 12).attempts(bans, fill)):
        assert (found.spots, found.score, found.clashes, found.suspects) == plain_attempt(graph, (9, 12, 0), banned, fill)
        assert found.banned == banned


def right_joints(graph, attempt, cells):
    return share_correct(assemble.joints_of(graph, attempt.spots), cells)


def test_a_ban_does_not_keep_a_piece_out(engine):
    shapes, cells = make_puzzle(engine, 9, 12, seed=1)
    graph = MatchGraph(shapes.edges, Settings(), engine)
    piece = cells.index((4, 6))
    banned = {(a, b) for a, b in zip(*(x.tolist() for x in graph.mutual_best()[2:])) if piece in (a // 4, b // 4)}
    assert len(banned) == 4
    shop = Workshop(graph, 9, 12)
    (grown,), (filled,) = shop.attempts([banned], fill=False), shop.attempts([banned])
    assert piece not in grown.spots
    assert filled.placed == 108 and right_joints(graph, filled, cells) == 1


@pytest.mark.parametrize("seed, planted", [(0, 8), (0, 12), (1, 12)])
def test_repair_finds_planted_false_joints(engine, monkeypatch, seed, planted):
    shapes, cells = make_puzzle(engine, 9, 12, seed=seed)
    # switch off the square check and the beam, which would otherwise step in first
    graph = MatchGraph(shapes.edges, replace(Settings(), use_squares=False), engine)
    planted = plant(graph, cells, planted, seed)
    monkeypatch.setattr(assemble, "beam", lambda *a, **k: {})
    solution = assemble.solve(graph)
    assert solution.method == "repair" and solution.complete
    assert share_correct(solution.joints, cells) == 1
    assert repair(graph, 9, 12)[0].banned & set(planted)


@pytest.mark.parametrize("seed, noise", [(0, 1.9), (0, 2.0), (4, 2.0), (3, 2.1)])
def test_repair_solves_very_rough_pieces(engine, seed, noise):
    shapes, cells = make_puzzle(engine, 9, 12, seed=seed, noise=noise)
    graph = MatchGraph(shapes.edges, Settings(), engine)
    best, made = repair(graph, 9, 12)
    assert made > 1  # one attempt was not enough
    assert best.placed == 108 and right_joints(graph, best, cells) == 1


def test_repair_gives_up_soon_when_a_piece_cannot_fit(engine):
    shapes, cells = make_puzzle(engine, 9, 12, seed=1, noise=1.0)
    others, _ = make_puzzle(engine, 6, 8, seed=99, noise=1.0)
    interior = cells.index((4, 6))
    kinds, other_kinds = shapes.edges.kind.reshape(-1, 4), others.edges.kind.reshape(-1, 4)
    studs = (kinds[interior] == STUD).sum()
    swap = next(o for o, k in enumerate(other_kinds) if FLAT not in k and (k == STUD).sum() == studs)
    rows = np.arange(108)
    rows[interior] = 108 + swap
    graph = MatchGraph(join([shapes, others], rows).edges, Settings(), engine)
    best, made = repair(graph, 9, 12)
    assert best.placed == 107 and interior not in best.spots
    cells[interior] = (-9, -9)  # no joint is expected there
    assert right_joints(graph, best, cells) == 1
    # the same layout scores the same in whatever order it grew, or repair would go on and on
    assert made < 2 * graph.settings.repair_tries * graph.settings.repair_width
