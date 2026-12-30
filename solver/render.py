"""Stage 7 pictures: the solved puzzle, and a sheet for checking corners and edges."""

import cupy as cp
import cv2
import numpy as np

from .gpu import groups, kernels
from .settings import Settings

TILE = 157  # as in picture.cu
GAP = 3  # between tiles
BLANK = 30  # grey of the empty table
SWEEPS = 60


class Gallery:
    """Small pictures of each piece, made while its photo is on the GPU anyway."""

    def __init__(self, settings: Settings):
        self.run = kernels(settings)
        self.names = []
        self.tiles = []  # one array per batch of photos: (pieces, TILE, TILE, 3)
        self.cutouts = []  # one tuple per batch: (first piece, cutouts, origins)

    def add(self, photos, shape, shapes):
        count, (tall, wide) = len(shapes), photos.shape[1:3]
        corner = cp.asarray(shapes.corner, np.int32)
        nearest = cp.full((count, TILE, TILE), 2**32 - 1, np.uint32)
        self.run.trace_sides(count, 256, shapes.outline, corner, shape, nearest)
        tiles = cp.empty((count, TILE, TILE, 3), np.uint8)
        pixels = count * TILE * TILE
        self.run.draw_tiles(
            groups(pixels, 256), 256, photos, shape, tall, wide, shapes.outline, corner, nearest, pixels, tiles
        )

        low, high = cp.stack([shapes.outline.min(1), shapes.outline.max(1)]).get()
        origin = np.floor(low) - 2
        side = int(np.ceil((high - origin).max() / 2)) + 2
        cover = cp.zeros((count, side, side + 1), np.float32)
        cutouts = cp.empty((count, side, side, 4), np.uint8)
        origin = cp.asarray(origin, np.float32)
        self.run.cover_outline(count, 256, shapes.outline, origin, side, cover)
        rows = count * side
        self.run.cut_out(groups(rows, 128), 128, photos, shape, tall, wide, origin, side, rows, cover, cutouts)

        self.tiles.append(tiles)
        self.cutouts.append((len(self.names), cutouts, origin))
        self.names += shapes.names


def write_name(image, name, x, y, size, colour):
    cv2.putText(image, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def piece_sheet(gallery, across=12):
    """Every photo with its four sides coloured and corners marked."""
    tiles = cp.concatenate(gallery.tiles)
    count, pitch = len(tiles), TILE + GAP
    down = groups(count, across)
    sheet = cp.zeros((down * across, pitch, pitch, 3), np.uint8)
    sheet[:count, :TILE, :TILE] = tiles
    sheet = sheet.reshape(down, across, pitch, pitch, 3).transpose(0, 2, 1, 3, 4)
    sheet = cp.ascontiguousarray(sheet.reshape(down * pitch, across * pitch, 3)).get()
    for i, name in enumerate(gallery.names):
        r, c = divmod(i, across)
        write_name(sheet, name, c * pitch + 4, r * pitch + 14, 0.42, (255, 255, 255))
    return sheet


def lay_out(run, solution, shapes):
    """(pieces, poses): the exact place of every piece that was placed, in photo
    pixels. A pose is the cosine and sine of the turn, then the shift."""
    piece = np.array(sorted(solution.spots, key=solution.spots.get))
    spot = np.array([solution.spots[p] for p in piece.tolist()])
    row_of = np.full(len(shapes), -1)
    row_of[piece] = np.arange(len(piece))
    mine, other = np.full((2, len(piece), 4), -1)
    if solution.joints:
        a, b = np.array([joint[:2] for joint in solution.joints]).T
        for x, y in ((a, b), (b, a)):
            row = row_of[x // 4]
            facing = (x + spot[row, 2]) % 4
            mine[row, facing], other[row, facing] = x, y
    following = np.where(other >= 0, row_of[other // 4], -1)

    # first guess: the centre of each piece in the middle of its cell
    angle = np.pi / 2 * spot[:, 2]
    turn = np.stack([np.cos(angle), np.sin(angle)], 1)
    outline = shapes.outline
    centre = outline.mean(1).get()[piece]
    pitch = float(shapes.edges.length.mean())
    shift = spot[:, 1::-1] * pitch - _turned(turn, centre)
    pose = cp.asarray(np.c_[turn, shift], np.float32)

    i32 = np.int32
    tie = cp.empty((len(piece), 4, 6), np.float32)
    run.tie_joints(len(piece), 128, shapes.edges.curve, cp.asarray(mine, i32), cp.asarray(other, i32), mine.size, tie)
    run.lay_out(
        1, 256, cp.asarray(spot[:, :2], i32), tie, cp.asarray(following, i32), len(piece),
        solution.rows + solution.cols, SWEEPS, pose,
    )  # fmt: skip
    return piece, spot, pose.get()


def _turned(turn, points):
    c, s = turn[..., 0], turn[..., 1]
    return np.stack([c * points[..., 0] - s * points[..., 1], s * points[..., 0] + c * points[..., 1]], -1)


def solution_picture(solution, shapes, gallery, poor, scale=0.4, margin=40):
    """The photos laid out as solved. Joints costing more than `poor` are red."""
    run = gallery.run
    piece, spot, pose = lay_out(run, solution, shapes)
    # level the whole puzzle: average lean of the pieces' own squared-up axes
    lean = np.arctan2(pose[:, 1], pose[:, 0]) - np.pi / 2 * spot[:, 2] + np.radians(shapes.tilt[piece])
    level = -np.angle(np.exp(1j * lean).mean())
    level = np.array([np.cos(level), np.sin(level)])
    pose = np.c_[_turned(level, pose[:, :2]), _turned(level, pose[:, 2:])]

    box = cp.empty((len(piece), 4), np.float32)
    run.find_boxes(len(piece), 32, shapes.outline, cp.asarray(piece, np.int32), cp.asarray(pose, np.float32), box)
    box = box.get()
    low = box[:, :2].min(0) - margin / scale
    pose[:, 2:] -= low
    box = (box - np.tile(low, 2)) * scale
    wide, tall = np.ceil(box[:, 2:].max(0) + margin).astype(int).tolist()
    corner = np.floor(box[:, :2]).astype(np.int32) - 1
    size = int(np.ceil((box[:, 2:] - corner).max())) + 2

    canvas = cp.zeros((tall, wide), np.uint64)
    blocks = groups(size * size, 256)
    for start, cutouts, origin in gallery.cutouts:
        here = np.where((piece >= start) & (piece < start + len(cutouts)))[0]
        run.paste(
            len(here) * blocks, 256, cutouts, origin, cutouts.shape[1], cp.asarray(piece[here] - start, np.int32),
            cp.asarray(pose[here], np.float32), cp.asarray(corner[here]), size, scale, tall, wide, canvas,
        )  # fmt: skip
    picture = cp.empty((tall, wide, 3), np.uint8)
    run.finish(groups(tall * wide, 256), 256, canvas, BLANK, tall * wide, picture)
    picture = picture.get()

    row_of = dict(zip(piece.tolist(), range(len(piece))))
    middle = np.take_along_axis(shapes.outline.get()[piece], shapes.corner[piece][:, :, None], 1).mean(1)
    middle = (_turned(pose[:, :2], middle) + pose[:, 2:]) * scale
    for p, (x, y) in zip(piece.tolist(), middle.astype(int).tolist()):
        write_name(picture, shapes.names[p], x - 16, y + 5, 0.5, (150, 60, 20))
    for a, _, cost in solution.joints:
        if cost > poor:
            at = pose[row_of[a // 4]]
            line = (_turned(at[:2], shapes.edges.curve[a].get()) + at[2:]) * scale
            cv2.polylines(picture, [np.round(line * 16).astype(np.int32)], False, (0, 0, 255), 3, cv2.LINE_AA, 4)
    return picture
