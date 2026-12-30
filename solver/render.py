"""Stage 7: the list of places, and the pictures: the solved puzzle, and a sheet for
checking corners and edges.

The gallery comes from an engine, which does the actual drawing.
"""

import cv2
import numpy as np

TILE = 157  # pixels across one photo on the piece sheet, as in picture.cu
GAP = 3  # between tiles
BLANK = 30  # grey of the empty table
SWEEPS = 60


def write_name(image, name, x, y, size, colour):
    cv2.putText(image, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def listing(solution, shapes):
    """The rows of solution.csv, headings first."""
    rows = [("piece", "row", "col", "quarter_turns_cw", "degrees_cw")]
    for p, (r, c, t) in sorted(solution.spots.items(), key=lambda kv: kv[1]):
        rows.append((shapes.names[p], r, c, t, round((90 * t - float(shapes.tilt[p])) % 360, 2)))
    return rows


def piece_sheet(gallery, across=12):
    """Every photo with its four sides coloured and corners marked."""
    sheet = gallery.sheet(across)
    for i, name in enumerate(gallery.names):
        r, c = divmod(i, across)
        write_name(sheet, name, c * (TILE + GAP) + 4, r * (TILE + GAP) + 14, 0.42, (255, 255, 255))
    return sheet


def lay_out(solution, shapes, gallery):
    """(pieces, spots, poses): the exact place of every piece that was placed, in photo
    pixels. A pose is the cosine and sine of the turn, then the shift.

    Pieces are placed corner to corner across the grid. Then they are refitted to their
    neighbours again and again, the two colours of a chessboard taking turns, so that the
    fitting error is shared evenly.
    """
    piece = np.array(sorted(solution.spots, key=solution.spots.get))
    spot = np.array([solution.spots[p] for p in piece.tolist()])
    row_of = np.full(len(shapes), -1)
    row_of[piece] = np.arange(len(piece))
    # one column per direction; -1 where a piece has no neighbour
    mine, other = np.full((2, len(piece), 4), -1)
    if solution.joints:
        a, b = np.array([joint[:2] for joint in solution.joints]).T
        for x, y in ((a, b), (b, a)):
            row = row_of[x // 4]
            facing = (x + spot[row, 2]) % 4
            mine[row, facing], other[row, facing] = x, y
    following = np.where(other >= 0, row_of[other // 4], -1)

    # first guess: every piece in the middle of its cell
    angle = np.pi / 2 * spot[:, 2]
    turn = np.stack([np.cos(angle), np.sin(angle)], 1)
    pitch = float(shapes.edges.length.mean())
    pose = np.c_[turn, spot[:, 1::-1] * pitch - _turned(turn, shapes.middle[piece])]
    return piece, spot, gallery.settle(shapes.edges.curve, mine, other, following, spot[:, :2], pose, SWEEPS)


def _turned(turn, points):
    c, s = turn[..., 0], turn[..., 1]
    return np.stack([c * points[..., 0] - s * points[..., 1], s * points[..., 0] + c * points[..., 1]], -1)


def straighten(solution, shapes, gallery):
    """(pieces, spots, poses, boxes): as lay_out, with the whole puzzle turned level and moved
    into the corner at (0, 0). A box is the lowest x and y, then the highest, of a piece."""
    piece, spot, pose = lay_out(solution, shapes, gallery)
    # level the whole puzzle: average lean of the pieces' own squared-up axes
    lean = np.arctan2(pose[:, 1], pose[:, 0]) - np.pi / 2 * spot[:, 2] + np.radians(shapes.tilt[piece])
    level = -np.angle(np.exp(1j * lean).mean())
    level = np.array([np.cos(level), np.sin(level)])
    pose = np.c_[_turned(level, pose[:, :2]), _turned(level, pose[:, 2:])]

    box = gallery.boxes(shapes.outline, piece, pose)
    low = box[:, :2].min(0)
    pose[:, 2:] -= low
    return piece, spot, pose, box - np.tile(low, 2)


def solution_picture(solution, shapes, gallery, poor, scale=0.4, margin=40):
    """The photos laid out as solved. Joints costing more than `poor` are red."""
    piece, _, pose, box = straighten(solution, shapes, gallery)
    pose[:, 2:] += margin / scale
    box = box * scale + margin
    wide, tall = np.ceil(box[:, 2:].max(0) + margin).astype(int).tolist()
    picture = gallery.paste(piece, pose, box, scale, (tall, wide), BLANK)

    row_of = dict(zip(piece.tolist(), range(len(piece))))
    middle = (_turned(pose[:, :2], shapes.middle[piece]) + pose[:, 2:]) * scale
    for p, (x, y) in zip(piece.tolist(), middle.astype(int).tolist()):
        write_name(picture, shapes.names[p], x - 16, y + 5, 0.5, (150, 60, 20))
    for a, _, cost in solution.joints:
        if cost > poor:
            at = pose[row_of[a // 4]]
            line = (_turned(at[:2], shapes.edges.curve[a]) + at[2:]) * scale
            cv2.polylines(picture, [np.round(line * 16).astype(np.int32)], False, (0, 0, 255), 3, cv2.LINE_AA, 4)
    return picture
