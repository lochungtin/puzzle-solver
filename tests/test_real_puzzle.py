"""The photographed puzzle. key.csv is only used here to check the answers."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from puzzles import shapes_of
from synthetic import share_correct, wobble

import score
from solver.__main__ import main
from solver.assemble import solve
from solver.load import in_batches, read_batches
from solver.match import MatchGraph
from solver.settings import Settings
from solver.shapes import FLAT, SOCKET, STUD, read_shapes

ROOT = Path(__file__).parent.parent
TRUTH = score.truth(score.read(ROOT / "key.csv"))


@pytest.fixture(scope="module")
def images():
    return {name: image for batch in read_batches(ROOT / "src" / "real") for name, image in zip(*batch)}


def solved(images, engine, settings=Settings()):
    shapes = read_shapes(in_batches(images), settings, engine)
    solution = solve(MatchGraph(shapes.edges, settings, engine))
    return solution, {shapes.names[p]: spot for p, spot in solution.spots.items()}


def test_pieces_have_the_expected_edges(images, engine):
    kind = read_shapes(in_batches(images), Settings(), engine).edges.kind.reshape(-1, 4)
    assert [(kind == k).sum() for k in (FLAT, STUD, SOCKET)] == [42, 195, 195]
    flats = (kind == FLAT).sum(1)
    assert np.bincount(flats).tolist() == [70, 34, 4]
    for row in kind[flats == 2]:
        where = np.where(row == FLAT)[0]
        assert (where[1] - where[0]) % 2 == 1  # corner pieces have adjacent flat sides


@pytest.mark.parametrize("search", ["auto", "fast"])
def test_command_line_solves_every_piece(tmp_path, engine, search):
    assert main([str(ROOT / "src" / "real"), "--out", str(tmp_path), "--search", search, "--device", engine.NAME]) == 0
    with open(tmp_path / "solution.csv", encoding="utf-8") as file:
        lines = list(csv.DictReader(file))
    found = {x["piece"]: (int(x["row"]), int(x["col"]), int(x["quarter_turns_cw"])) for x in lines}
    assert score.compare(found, TRUTH) == (108, 108, 195, 195)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["complete"] and report["device"].startswith(engine.NAME.upper())
    assert cv2.imread(str(tmp_path / "solution.png")).shape[1] > 1000
    assert cv2.imread(str(tmp_path / "pieces.png")).shape == (9 * 160, 12 * 160, 3)


@pytest.mark.parametrize("threshold", [40, 60])
def test_threshold_is_not_critical(images, engine, threshold):
    _, found = solved(images, engine, replace(Settings(), threshold=float(threshold)))
    assert score.compare(found, TRUTH) == (108, 108, 195, 195)


@pytest.mark.parametrize("seed", [0, 1])
def test_photos_turned_to_any_angle(images, engine, seed):
    rng = np.random.default_rng(seed)
    turned = {}
    for name, image in images.items():
        size = 760  # large enough for the corners of the turned photo
        matrix = cv2.getRotationMatrix2D((264, 264), rng.uniform(0, 360), 1)
        matrix[:, 2] += size / 2 - 264
        turned[name] = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_CUBIC, borderValue=(20, 20, 20))
    solution, found = solved(turned, engine)
    assert solution.complete
    # The turn is now unknown to the key, so compare positions only.
    cells = {p: spot[:2] for p, spot in found.items()}
    right = [{p: spot[:2] for p, spot in t.items()} for t in (TRUTH, score.half_turn(TRUTH))]
    assert cells in right


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_twice_the_usual_error_is_no_problem(images, engine, seed):
    """With seed 0, a true joint is missing from the first candidates. The solver must
    not settle for the complete but wrong grid that is possible without it."""
    rng = np.random.default_rng(seed)
    shapes = read_shapes(in_batches(images), Settings(), engine)
    rough = [outline + wobble(len(outline), 1.3, rng) for outline in shapes.outline.astype(float)]
    graph = MatchGraph(shapes_of(rough, engine).edges, Settings(), engine)
    assert 1.7 < graph.typical < 1.9  # the real photos give 0.86
    solution = solve(graph)
    assert solution.complete
    assert share_correct(solution.joints, [TRUTH[name][:2] for name in shapes.names]) == 1


def test_a_lost_piece_leaves_one_hole(images, engine):
    fewer = {name: image for name, image in images.items() if name != "056"}
    solution, found = solved(fewer, engine)
    assert solution.complete and solution.missing == 1
    want = {p: spot for p, spot in TRUTH.items() if p != "056"}
    assert score.compare(found, want)[0] == 107


def test_scoring_accepts_half_a_turn_but_not_mistakes():
    assert score.compare(score.half_turn(TRUTH), TRUTH) == (108, 108, 195, 195)
    wrong = dict(TRUTH)
    wrong["000"], wrong["001"] = wrong["001"], wrong["000"]
    placed, _, joints, _ = score.compare(wrong, TRUTH)
    assert placed == 106 and joints < 195
