"""The GPU and the CPU must come to the same results, step by step."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from puzzles import make_puzzle
from synthetic import cut, photograph, share_correct

from solver import assemble, device
from solver.load import in_batches
from solver.match import MatchGraph
from solver.render import lay_out, piece_sheet, solution_picture
from solver.repair import Workshop
from solver.settings import Settings
from solver.shapes import read_shapes


@pytest.fixture(scope="module")
def engines():
    try:
        return [device.start(name, Settings())[0] for name in ("gpu", "cpu")]
    except device.NoGPU as reason:
        pytest.skip(f"the GPU cannot be used: {reason}")


@pytest.fixture(scope="module")
def read(engines):
    """[(shapes, gallery)] of the same photos."""
    photos = {f"{i:02d}": photograph(outline, 576, i) for i, outline in enumerate(cut(5, 7, seed=4, noise=0.7)[0])}
    galleries = [engine.Gallery(Settings()) for engine in engines]
    return [(read_shapes(in_batches(photos), Settings(), *pair), pair[1]) for pair in zip(engines, galleries)]


def test_both_have_what_the_shared_code_needs(engines):
    assert engines[0].__all__ == engines[1].__all__
    for engine in engines:
        assert all(hasattr(engine, name) for name in engine.__all__)


def test_shapes_agree(read):
    (a, _), (b, _) = read
    assert a.names == b.names
    assert np.array_equal(a.corner, b.corner) and np.array_equal(a.edges.kind, b.edges.kind)
    for x, y, limit in (
        (a.outline, b.outline, 0.005),
        (a.edges.curve, b.edges.curve, 0.01),
        (a.edges.length, b.edges.length, 0.005),
        (a.edges.height, b.edges.height, 0.005),
        (a.tilt, b.tilt, 0.001),
        (np.minimum(a.margin, 1e3), np.minimum(b.margin, 1e3), 0.001),  # some are infinite
    ):
        assert x.shape == y.shape and np.abs(x - y).max() < limit
    for x, y in zip(vars(a).values(), vars(b).values()):
        assert type(x) is type(y)


@pytest.mark.parametrize("mode", ["full", "fast"])
def test_scores_agree(engines, mode):
    edges = make_puzzle(engines[1], 9, 12, seed=11, noise=0.8)[0].edges
    a, b = (MatchGraph(edges, Settings(), engine, mode) for engine in engines)
    assert a.stats == b.stats
    known = ~np.isnan(a.cost)
    assert np.array_equal(known, ~np.isnan(b.cost))
    assert np.abs(a.cost - b.cost)[known].max() < 0.002
    assert (a.near[:, 0] == b.near[:, 0]).mean() > 0.99
    assert a.typical == pytest.approx(b.typical, abs=1e-3)


@pytest.mark.parametrize("seed, noise", [(6, 1.0), (1, 2.0), (4, 2.0)])
def test_beams_of_the_same_width_agree(engines, seed, noise):
    shapes, cells = make_puzzle(engines[1], 9, 12, seed=seed, noise=noise)
    found = []
    for engine in engines:
        graph = MatchGraph(shapes.edges, Settings(), engine)
        graph.allow_all_joints()
        spots = assemble.beam(graph, 12, 9, 0, 1000)
        # compare joints, because one may have the whole puzzle upside down
        found.append({graph.link(a, b) for a, b, _ in assemble.joints_of(graph, spots)})
    assert found[0] == found[1] and len(found[0]) == 195
    assert share_correct(found[0], cells) == 1


def test_repair_can_score_joints_as_it_goes(engines):
    edges = make_puzzle(engines[1], 9, 12, seed=4, noise=2.0)[0].edges
    settings = replace(Settings(), full_search_limit=0, keep=8)
    graphs = [MatchGraph(edges, settings, engine) for engine in engines]
    unscored = np.isnan(graphs[1].cost).sum()
    shops = [Workshop(graph, 9, 12) for graph in graphs]
    assert not np.isnan(graphs[0].cost).any()
    assert np.isnan(graphs[1].cost).sum() == unscored
    matches = list(zip(*(x.tolist() for x in graphs[0].mutual_best()[2:])))
    bans = [frozenset(matches[:count]) for count in (0, 1, 5)]
    a, b = (shop.attempts(bans) for shop in shops)
    assert [x.spots for x in a] == [x.spots for x in b]
    assert [x.score for x in a] == pytest.approx([x.score for x in b], abs=0.05)
    assert 0 < np.isnan(graphs[1].cost).sum() < unscored
    known = ~np.isnan(graphs[1].cost)
    assert np.abs(graphs[0].cost - graphs[1].cost)[known].max() < 0.002


def test_pictures_agree(engines, read):
    solutions = [assemble.solve(MatchGraph(shapes.edges, Settings(), engine)) for engine, (shapes, _) in zip(engines, read)]
    a, b = (lay_out(solution, *pair) for solution, pair in zip(solutions, read))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.abs(a[2] - b[2]).max() < 0.05
    for draw in (
        lambda solution, shapes, gallery: piece_sheet(gallery),
        lambda solution, shapes, gallery: solution_picture(solution, shapes, gallery, np.inf),
    ):
        x, y = (draw(solution, *pair) for solution, pair in zip(solutions, read))
        assert x.shape == y.shape
        # blurred, because lines and rims are drawn a little differently
        apart = np.abs(cv2.blur(x, (7, 7)).astype(int) - cv2.blur(y, (7, 7)))
        assert np.median(apart) <= 1 and apart.max() < 40
