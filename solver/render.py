"""Stage 7 pictures: the solved puzzle, and a sheet for checking corners and edges."""

import cv2
import numpy as np

from .cores import on_every_core

TILE = 157  # pixels across one photo on the piece sheet
GAP = 3  # between tiles
BLANK = 30  # grey of the empty table
SWEEPS = 60
SIDE_COLOURS = ((60, 60, 255), (60, 200, 60), (255, 120, 40), (0, 200, 255))


class Gallery:
    """Small pictures of each piece, made while its photo is at hand."""

    def __init__(self):
        self.names = []
        self.tiles = []  # for the piece sheet
        self.cutouts = []  # for the solution: (half-size cutout, its place in the photo)

    def add(self, images, shapes):
        self.names += shapes.names
        self.tiles += on_every_core(_draw_tile, images, shapes.outline, shapes.corner)
        self.cutouts += on_every_core(_cut_out, images, shapes.outline)


def _draw_tile(image, outline, corner):
    """The photo with its four sides coloured and its corners marked, made small."""
    view, path = image.copy(), np.round(outline).astype(np.int32)
    for a, b, colour in zip(corner, np.roll(corner, -1), SIDE_COLOURS):
        side = path[np.arange(a, a + (b - a) % len(path) + 1) % len(path)]
        cv2.polylines(view, [side], False, colour, 7)
    for x, y in outline[corner]:
        cv2.circle(view, (round(x), round(y)), 12, (255, 0, 255), -1)
    return cv2.resize(view, (TILE, TILE), interpolation=cv2.INTER_AREA)


def _cut_out(image, outline):
    """(cutout, origin): the piece at half size on a transparent ground. Pixels hold
    blue, green and red, each times the share of the pixel that is covered, then the share."""
    origin = np.maximum(np.floor(outline.min(0)).astype(int) - 2, 0)
    room = np.array(image.shape[1::-1]) - origin
    wide, tall = np.minimum(np.ceil(outline.max(0) - origin).astype(int) + 3, room) // 2 * 2
    crop = image[origin[1] : origin[1] + tall, origin[0] : origin[0] + wide]
    # drawn at twice the size of the photo, so that the rim comes out smooth
    mask, points = np.zeros((2 * tall, 2 * wide), np.uint8), 2 * (outline - origin) + 0.5
    cv2.fillPoly(mask, [np.round(points * 256).astype(np.int32)], 255, cv2.LINE_8, 8)
    colour, cover = (cv2.resize(x, (wide // 2, tall // 2), interpolation=cv2.INTER_AREA) for x in (crop, mask))
    cutout = np.zeros((tall // 2 + 2, wide // 2 + 2, 4), np.uint8)  # with an empty margin
    cutout[1:-1, 1:-1, :3] = (colour.astype(np.uint16) * cover[..., None] + 127) // 255
    cutout[1:-1, 1:-1, 3] = cover
    return cutout, origin - 2


def write_name(image, name, x, y, size, colour):
    cv2.putText(image, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def piece_sheet(gallery, across=12):
    """Every photo with its four sides coloured and corners marked."""
    pitch = TILE + GAP
    sheet = np.zeros((-(-len(gallery.tiles) // across) * pitch, across * pitch, 3), np.uint8)
    for i, (name, tile) in enumerate(zip(gallery.names, gallery.tiles)):
        r, c = divmod(i, across)
        sheet[r * pitch : r * pitch + TILE, c * pitch : c * pitch + TILE] = tile
        write_name(sheet, name, c * pitch + 4, r * pitch + 14, 0.42, (255, 255, 255))
    return sheet


def lay_out(solution, shapes):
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

    # What a fit needs to know about a joint: the mean of both curves and how the two line
    # up. With these, a fit costs the same however many points the curves have.
    curve, centred = shapes.edges.curve, shapes.edges.centred
    ours, theirs = curve[mine].mean(2), curve[other].mean(2)
    line = _line_up(centred[mine], centred[other]).mean(2)

    # first guess: the centre of each piece in the middle of its cell
    angle = np.pi / 2 * spot[:, 2]
    turn = np.stack([np.cos(angle), np.sin(angle)], 1)
    pitch = float(shapes.edges.length.mean())
    pose = np.c_[turn, spot[:, 1::-1] * pitch - _turned(turn, shapes.outline[piece].mean(1))]

    def refit(rows, directions):
        """The poses that best join these pieces to their neighbours in some directions."""
        pick = np.ix_(rows, directions)
        use = (following[pick] >= 0)[..., None]
        near = pose[following[pick]]
        goal = _turned(near[..., :2], theirs[pick]) + near[..., 2:]
        lined = _turned(near[..., :2], line[pick]) + _line_up(ours[pick], goal)
        count = use.sum(1)
        a, b = ((x * use).sum(1) / count for x in (ours[pick], goal))
        total = (lined * use).sum(1) - count * _line_up(a, b)
        turn = total / np.maximum(np.hypot(total[:, 0], total[:, 1]), 1e-9)[:, None]
        pose[rows] = np.c_[turn, b - _turned(turn, a)]

    diagonal, joined = spot[:, 0] + spot[:, 1], following >= 0
    for d in range(1, diagonal.max() + 1):
        refit(np.nonzero((diagonal == d) & joined[:, [0, 3]].any(1))[0], [0, 3])  # up and left
    colours = [np.nonzero((diagonal % 2 == k) & joined.any(1))[0] for k in (0, 1)]
    for _ in range(SWEEPS):
        for rows in colours:
            refit(rows, [0, 1, 2, 3])
    return piece, spot, pose


def _turned(turn, points):
    c, s = turn[..., 0], turn[..., 1]
    return np.stack([c * points[..., 0] - s * points[..., 1], s * points[..., 0] + c * points[..., 1]], -1)


def _line_up(p, q):
    """The dot and the cross product of p and q, which give the turn from one to the other."""
    return np.stack([(p * q).sum(-1), p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]], -1)


def solution_picture(solution, shapes, gallery, poor, scale=0.4, margin=40):
    """The photos laid out as solved. Joints costing more than `poor` are red."""
    piece, spot, pose = lay_out(solution, shapes)
    # level the whole puzzle: average lean of the pieces' own squared-up axes
    lean = np.arctan2(pose[:, 1], pose[:, 0]) - np.pi / 2 * spot[:, 2] + np.radians(shapes.tilt[piece])
    level = -np.angle(np.exp(1j * lean).mean())
    level = np.array([np.cos(level), np.sin(level)])
    pose = np.c_[_turned(level, pose[:, :2]), _turned(level, pose[:, 2:])]

    outline = _turned(pose[:, None, :2], shapes.outline[piece]) + pose[:, None, 2:]
    low, high = outline.min(1), outline.max(1)
    start = low.min(0) - margin / scale
    pose[:, 2:] -= start
    low, high = (low - start) * scale, (high - start) * scale
    wide, tall = np.ceil(high.max(0) + margin).astype(int).tolist()

    def turned_cutout(p, at, low, high):
        cutout, origin = gallery.cutouts[p]
        left, top = corner = np.floor(low).astype(int) - 1
        size = np.ceil(high).astype(int) + 2 - corner
        c, s = 2 * scale * at[:2]
        shift = scale * (_turned(at[:2], origin + 0.5) + at[2:]) - corner
        matrix = np.array([[c, -s, shift[0]], [s, c, shift[1]]])
        return left, top, cv2.warpAffine(cutout, matrix, size.tolist(), flags=cv2.INTER_LINEAR)

    # Colours and covered shares are added up, so the order does not matter and neighbours
    # blend without a seam.
    canvas = np.zeros((tall, wide, 4), np.uint16)
    for left, top, cutout in on_every_core(turned_cutout, piece.tolist(), pose, low, high):
        canvas[top : top + cutout.shape[0], left : left + cutout.shape[1]] += cutout
    picture = np.empty((tall, wide, 3), np.uint8)

    def finish(rows):
        part = canvas[rows].astype(np.float32)
        cover = part[..., 3:] / 255
        picture[rows] = part[..., :3] / np.maximum(cover, 1) + BLANK * np.maximum(1 - cover, 0) + 0.5

    on_every_core(finish, [slice(top, top + 64) for top in range(0, tall, 64)])

    middle = np.take_along_axis(shapes.outline[piece], shapes.corner[piece][:, :, None], 1).mean(1)
    middle = (_turned(pose[:, :2], middle) + pose[:, 2:]) * scale
    for p, (x, y) in zip(piece.tolist(), middle.astype(int).tolist()):
        write_name(picture, shapes.names[p], x - 16, y + 5, 0.5, (150, 60, 20))
    row_of = dict(zip(piece.tolist(), range(len(piece))))
    for a, _, cost in solution.joints:
        if cost > poor:
            at = pose[row_of[a // 4]]
            line = (_turned(at[:2], shapes.edges.curve[a]) + at[2:]) * scale
            cv2.polylines(picture, [np.round(line * 16).astype(np.int32)], False, (0, 0, 255), 3, cv2.LINE_AA, 4)
    return picture
