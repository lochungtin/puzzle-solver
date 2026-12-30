import cv2
import numpy as np
import pytest
from synthetic import cut, photograph

from solver.assemble import solve
from solver.load import in_batches
from solver.match import MatchGraph
from solver.png import write_png
from solver.render import GAP, TILE, lay_out, piece_sheet, solution_picture
from solver.settings import Settings
from solver.shapes import read_shapes


@pytest.mark.parametrize("shape", [(1, 1), (5, 7), (24, 3), (300, 401), (1000, 640)])
def test_png_files_read_back_unchanged(tmp_path, shape):
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (*shape, 3), np.uint8)
    smooth = np.broadcast_to(np.arange(shape[1])[None, :, None] % 256, (*shape, 3)).astype(np.uint8)
    for image in (noise, smooth):
        write_png(tmp_path / "x.png", image)
        assert np.array_equal(cv2.imread(str(tmp_path / "x.png")), image)


@pytest.fixture(scope="module")
def solved(engine):
    outlines, _ = cut(4, 6, seed=1, noise=0.7)
    photos = {f"{i:02d}": photograph(outline, 576, i) for i, outline in enumerate(outlines)}
    gallery = engine.Gallery(Settings())
    shapes = read_shapes(in_batches(photos), Settings(), engine, gallery)
    graph = MatchGraph(shapes.edges, Settings(), engine)
    solution = solve(graph)
    assert solution.complete
    return shapes, gallery, graph, solution


def test_cutouts_cover_each_piece(engine, solved):
    shapes, gallery, _, _ = solved
    cutouts = gallery.cutouts
    if engine.NAME == "gpu":  # these come in batches
        cutouts = [pair for _, several, origins in cutouts for pair in zip(several.get(), origins.get())]
    assert len(cutouts) == len(shapes)
    for (cutout, origin), outline in zip(cutouts, shapes.outline):
        cover = cutout[..., 3].astype(float) / 255
        # OpenCV also fills the pixels under the line, which adds a quarter of a pixel all round
        rim = cv2.arcLength(outline, True) / 4 if engine.NAME == "cpu" else 0
        assert cover.sum() * 4 == pytest.approx(cv2.contourArea(outline) + rim, rel=2e-3)
        assert (cover[[0, -1]] == 0).all() and (cover[:, [0, -1]] == 0).all()
        assert (cutout[..., :3].max(2) <= cutout[..., 3]).all()
        # the middle of the covered part is the middle of the outline (OpenCV rounds rows)
        y, x = np.indices(cover.shape)
        middle = np.array([(x * cover).sum(), (y * cover).sum()]) / cover.sum() * 2 + origin + 0.5
        moments = cv2.moments(outline)
        assert np.abs(middle - np.array([moments["m10"], moments["m01"]]) / moments["m00"]).max() < 0.2


def test_sheet_shows_every_piece_with_its_corners(solved):
    shapes, gallery, _, _ = solved
    sheet = piece_sheet(gallery, across=5)
    assert sheet.shape == (5 * (TILE + GAP), 5 * (TILE + GAP), 3)
    for i in range(len(shapes)):
        r, c = divmod(i, 5)
        tile = sheet[r * (TILE + GAP) :, c * (TILE + GAP) :]
        for x, y in shapes.outline[i][shapes.corner[i]] * TILE / 576:
            assert tile[int(y), int(x)].tolist() == [255, 0, 255]


def test_layout_brings_matching_edges_together(solved):
    shapes, gallery, _, solution = solved
    piece, _, pose = lay_out(solution, shapes, gallery)
    place = dict(zip(piece.tolist(), pose))
    curve = shapes.edges.curve

    def posed(edge):
        c, s, x, y = place[edge // 4]
        return curve[edge] @ np.array([[c, -s], [s, c]]).T + (x, y)

    for a, b, cost in solution.joints:
        apart = np.sqrt(((posed(a) - posed(b)) ** 2).sum(1).mean())
        assert apart < cost + 2.5  # pixels; the pieces are about 290 across


def test_picture_is_full_of_pieces_without_seams_or_gaps(solved):
    shapes, gallery, graph, solution = solved
    picture = solution_picture(solution, shapes, gallery, 2 * graph.typical)
    tall, wide = picture.shape[:2]
    assert wide > tall
    assert (picture[[0, -1]] == 30).all() and (picture[:, [0, -1]] == 30).all()
    inside = picture[60:-60, 60:-60, 1]
    # the photographed pieces are light grey, their names dark blue, the seams thin
    assert np.median(inside) > 190 and inside.max() < 225
    assert (inside > 150).mean() > 0.93


def test_loose_joints_are_drawn_in_red(solved):
    shapes, gallery, _, solution = solved
    red = lambda poor: (solution_picture(solution, shapes, gallery, poor) == (0, 0, 255)).all(2).sum()
    assert red(np.inf) == 0
    assert red(0) > 1000
