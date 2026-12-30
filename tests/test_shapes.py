"""Stages 1 to 4, checked against plain implementations that run on the CPU."""

import cv2
import numpy as np
import pytest
from puzzles import make_puzzle, shapes_of
from skimage.measure import find_contours
from synthetic import cut, photograph, resample

from solver.load import in_batches
from solver.settings import Settings
from solver.shapes import FLAT, SOCKET, STUD, read_shapes


def plain_outline(image, settings=Settings()):
    """What the outline kernels should find, using OpenCV, skimage and NumPy."""
    soft = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    points = max(find_contours(soft.astype(float), settings.threshold), key=len)[:-1, ::-1]
    x, y = points.T
    if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:
        points = points[::-1]
    n, sigma = settings.outline_points, settings.outline_smooth
    points = resample(np.r_[points, points[:1]], n + 1)[:-1]
    reach = int(4 * sigma) + 1
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    around = points[(np.arange(n)[:, None] + np.arange(-reach, reach + 1)) % n]
    return (around * (weight / weight.sum())[:, None]).sum(1)


@pytest.fixture(scope="module")
def photos():
    outlines, _ = cut(4, 5, seed=3, noise=0.7)
    return {f"piece {i}": photograph(outline, 576, i) for i, outline in enumerate(outlines)}


def read(photos):
    return read_shapes(in_batches(photos), Settings())


def test_outlines_match_a_plain_implementation(photos):
    found = read(photos).outline.get()
    for outline, photo in zip(found, photos.values()):
        assert np.abs(outline - plain_outline(photo)).max() < 0.005


def test_photos_of_different_sizes_can_share_a_batch(photos):
    rng = np.random.default_rng(0)
    mixed, corner = {}, {}
    for name, photo in photos.items():
        top, left, bottom, right = rng.integers(0, 90, 4)
        mixed[name] = cv2.copyMakeBorder(photo, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        corner[name] = left, top
    same, moved = read(photos), read(mixed)
    for i, name in enumerate(photos):
        # the outline may start at another point, so compare what follows from it
        assert np.abs(moved.outline[i].get().mean(0) - same.outline[i].get().mean(0) - corner[name]).max() < 0.05
    assert np.array_equal(moved.edges.kind, same.edges.kind)
    apart = np.abs(moved.edges.length - same.edges.length)
    # two neighbouring points can be equally sharp, so a corner may move by one point
    assert np.median(apart) < 0.001 and apart.max() < 2


def test_edges_are_labelled_as_they_were_cut():
    shapes, cells = make_puzzle(6, 9, seed=8)
    kind = shapes.edges.kind.reshape(-1, 4)
    assert (kind == STUD).sum() == (kind == SOCKET).sum() == 5 * 9 + 6 * 8
    for (r, c), row in zip(cells, kind):
        assert (row == FLAT).sum() == (r in (0, 5)) + (c in (0, 8))


def test_curves_run_from_corner_to_corner():
    shapes, _ = make_puzzle(3, 4, seed=1)
    edges, outline = shapes.edges, shapes.outline.get()
    curve = edges.curve.get()
    for edge in range(len(edges.kind)):
        piece, side = divmod(edge, 4)
        ends = outline[piece][shapes.corner[piece][[side, (side + 1) % 4]]]
        if edges.kind[edge] == SOCKET:
            ends = ends[::-1]
        assert np.abs(curve[edge][[0, -1]] - ends).max() < 1e-3
        step = np.linalg.norm(np.diff(curve[edge], axis=0), axis=1)
        assert step.max() < 1.05 * np.median(step)
        assert edges.length[edge] == pytest.approx(np.linalg.norm(ends[1] - ends[0]), abs=1e-3)


def test_turning_a_piece_changes_only_its_tilt():
    outlines, _ = cut(2, 3, seed=5)
    c, s = np.cos(0.6), np.sin(0.6)
    turned = [outline @ np.array([[c, -s], [s, c]]).T for outline in outlines]
    a, b = shapes_of(outlines), shapes_of(turned)
    for i in range(len(a)):
        shift = [k for k in range(4) if np.allclose(np.roll(a.edges.length[4 * i : 4 * i + 4], k), b.edges.length[4 * i : 4 * i + 4], atol=0.01)]
        assert len(shift) == 1
        turn = (b.tilt[i] - a.tilt[i] + 90 * shift[0]) % 360
        assert turn == pytest.approx(np.degrees(0.6), abs=0.05)


def test_photos_too_large_for_the_kernels_are_refused():
    with pytest.raises(ValueError, match="at most 4096 pixels across, not 4098"):
        read({"wide": np.zeros((8, 4098, 3), np.uint8)})


def test_unreadable_photos_are_reported_by_name(photos):
    piece = next(iter(photos.values()))
    bad = {
        "good": piece,
        "empty": np.full_like(piece, 20),
        "cut off": np.roll(piece, 250, axis=1),
        "twice": np.hstack([piece, piece]),
        "round": cv2.circle(np.full_like(piece, 20), (288, 288), 150, (200, 200, 200), -1),
    }
    with pytest.raises(ValueError) as error:
        read(bad)
    lines = str(error.value).split("\n  ")[1:]
    assert lines == [
        "empty: no outline found",
        "cut off: the piece touches the edge of the image",
        "twice: more than one large outline",
        "round: only 0 corner candidates",
    ]
