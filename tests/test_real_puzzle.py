"""The photographed puzzle. key.csv is only used here to check the answers."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

import score
from solver.__main__ import main
from solver.assemble import solve
from solver.edges import FLAT, SOCKET, STUD, make_edges
from solver.load import load_images, pieces_from_images
from solver.match import MatchGraph
from solver.settings import Settings

ROOT = Path(__file__).parent.parent
TRUTH = score.truth(score.read(ROOT / "key.csv"))


@pytest.fixture(scope="module")
def images():
    return load_images(ROOT / "src")


def solved(images, settings=Settings()):
    pieces = pieces_from_images(images, settings)
    solution = solve(MatchGraph(make_edges(pieces, settings), settings))
    return pieces, solution, {pieces[p].name: spot for p, spot in solution.spots.items()}


def test_pieces_have_the_expected_edges(images):
    kind = make_edges(pieces_from_images(images, Settings()), Settings()).kind.reshape(-1, 4)
    assert [(kind == k).sum() for k in (FLAT, STUD, SOCKET)] == [42, 195, 195]
    flats = (kind == FLAT).sum(1)
    assert np.bincount(flats).tolist() == [70, 34, 4]
    for row in kind[flats == 2]:
        where = np.where(row == FLAT)[0]
        assert (where[1] - where[0]) % 2 == 1  # corner pieces have adjacent flat sides


def test_command_line_solves_every_piece(tmp_path):
    assert main([str(ROOT / "src"), "--out", str(tmp_path)]) == 0
    with open(tmp_path / "solution.csv", encoding="utf-8") as file:
        lines = list(csv.DictReader(file))
    found = {x["piece"]: (int(x["row"]), int(x["col"]), int(x["quarter_turns_cw"])) for x in lines}
    assert score.compare(found, TRUTH) == (108, 108, 195, 195)
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["complete"]
    assert (tmp_path / "solution.png").exists() and (tmp_path / "pieces.png").exists()


@pytest.mark.parametrize("threshold", [40, 60])
def test_threshold_is_not_critical(images, threshold):
    _, _, found = solved(images, replace(Settings(), threshold=float(threshold)))
    assert score.compare(found, TRUTH) == (108, 108, 195, 195)


@pytest.mark.parametrize("seed", [0, 1])
def test_photos_turned_to_any_angle(images, seed):
    rng = np.random.default_rng(seed)
    turned = {}
    for name, image in images.items():
        size = 760  # large enough for the corners of the turned photo
        matrix = cv2.getRotationMatrix2D((264, 264), rng.uniform(0, 360), 1)
        matrix[:, 2] += size / 2 - 264
        turned[name] = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_CUBIC, borderValue=(20, 20, 20))
    _, solution, found = solved(turned)
    assert solution.complete
    # The turn is now unknown to the key, so compare positions only.
    cells = {p: spot[:2] for p, spot in found.items()}
    right = [{p: spot[:2] for p, spot in t.items()} for t in (TRUTH, score.half_turn(TRUTH))]
    assert cells in right


def test_a_lost_piece_leaves_one_hole(images):
    fewer = {name: image for name, image in images.items() if name != "056"}
    _, solution, found = solved(fewer)
    assert solution.complete and solution.missing == 1
    want = {p: spot for p, spot in TRUTH.items() if p != "056"}
    assert score.compare(found, want)[0] == 107


def test_scoring_accepts_half_a_turn_but_not_mistakes():
    assert score.compare(score.half_turn(TRUTH), TRUTH) == (108, 108, 195, 195)
    wrong = dict(TRUTH)
    wrong["000"], wrong["001"] = wrong["001"], wrong["000"]
    placed, _, joints, _ = score.compare(wrong, TRUTH)
    assert placed == 106 and joints < 195
