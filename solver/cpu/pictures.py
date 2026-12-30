"""Stage 7 on the CPU: the drawing, and the exact places of the pieces."""

import cv2
import numpy as np
from numba import njit

from ..render import GAP, TILE
from .cores import on_every_core

SIDE_COLOURS = ((60, 60, 255), (60, 200, 60), (255, 120, 40), (0, 200, 255))


class Gallery:
    """Small pictures of each piece, made while its photo is at hand."""

    def __init__(self, settings):
        self.names = []
        self.tiles = []  # for the piece sheet
        self.cutouts = []  # for the solution: (half-size cutout, its place in the photo)

    def add(self, photos, shapes):
        self.names += shapes.names
        self.tiles += on_every_core(_draw_tile, photos, shapes.outline, shapes.corner)
        self.cutouts += on_every_core(_cut_out, photos, shapes.outline)

    def sheet(self, across):
        """The tiles side by side, `across` to a row."""
        pitch = TILE + GAP
        sheet = np.zeros((-(-len(self.tiles) // across) * pitch, across * pitch, 3), np.uint8)
        for i, tile in enumerate(self.tiles):
            r, c = divmod(i, across)
            sheet[r * pitch : r * pitch + TILE, c * pitch : c * pitch + TILE] = tile
        return sheet

    def settle(self, curve, mine, other, following, cell, pose, sweeps):
        """The poses after fitting the pieces to their neighbours. See render.lay_out."""
        pose = pose.copy()
        _settle(curve, mine, other, following, cell.sum(1), pose, sweeps)
        return pose

    def boxes(self, outline, piece, pose):
        """Lowest x and y, then highest x and y, of each piece in its pose."""
        return _boxes(outline, piece, pose)

    def paste(self, piece, pose, box, scale, shape, blank):
        """A picture of the given shape with the pieces in their poses. `box` is in its pixels."""

        def turned_cutout(p, pose, box):
            cutout, origin = self.cutouts[p]
            corner = np.floor(box[:2]).astype(int) - 1
            size = np.ceil(box[2:]).astype(int) + 2 - corner
            c, s, x, y = pose
            turn = scale * np.array([[c, -s], [s, c]])
            shift = turn @ (origin + 0.5) + scale * np.array([x, y]) - corner
            matrix = np.c_[2 * turn, shift]
            return *corner.tolist(), cv2.warpAffine(cutout, matrix, size.tolist(), flags=cv2.INTER_LINEAR)

        # Colours and covered shares are added up, so the order does not matter and neighbours
        # blend without a seam.
        canvas = np.zeros((*shape, 4), np.uint16)
        for left, top, cutout in on_every_core(turned_cutout, piece.tolist(), pose, box):
            canvas[top : top + cutout.shape[0], left : left + cutout.shape[1]] += cutout
        picture = np.empty((*shape, 3), np.uint8)

        def finish(rows):
            part = canvas[rows].astype(np.float32)
            cover = part[..., 3:] / 255
            picture[rows] = part[..., :3] / np.maximum(cover, 1) + blank * np.maximum(1 - cover, 0) + 0.5

        on_every_core(finish, [slice(top, top + 64) for top in range(0, shape[0], 64)])
        return picture


def _draw_tile(image, outline, corner):
    """The photo with its four sides coloured and its corners marked, made small."""
    view, path = image.copy(), np.round(outline).astype(np.int32)
    for a, b, colour in zip(corner, np.roll(corner, -1), SIDE_COLOURS):
        side = path[np.arange(a, a + (b - a) % len(path) + 1) % len(path)]
        cv2.polylines(view, [side], False, colour, 7)
    for x, y in outline[corner].tolist():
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


# -------------------------------------------------------------------- layout


@njit(nogil=True, cache=True)
def _settle(curve, mine, other, following, diagonal, pose, sweeps):
    count, points = len(pose), curve.shape[1]
    # What a fit needs to know about a joint: the mean of both curves and how the two line
    # up. With these, a fit costs the same however many points the curves have.
    tie = np.zeros((count, 4, 6))
    for i in range(count):
        for d in range(4):
            if mine[i, d] < 0:
                continue
            p, q, t = curve[mine[i, d]], curve[other[i, d]], tie[i, d]
            for k in range(points):
                t[0] += p[k, 0] / points
                t[1] += p[k, 1] / points
                t[2] += q[k, 0] / points
                t[3] += q[k, 1] / points
            for k in range(points):
                x, y, u, v = p[k, 0] - t[0], p[k, 1] - t[1], q[k, 0] - t[2], q[k, 1] - t[3]
                t[4] += (x * u + y * v) / points
                t[5] += (x * v - y * u) / points
    for d in range(1, diagonal.max() + 1):
        for i in range(count):
            if diagonal[i] == d:
                _refit(tie, following, pose, i, 0b1001)  # up and left
    for half in range(2 * sweeps):
        for i in range(count):
            if diagonal[i] % 2 == half % 2:
                _refit(tie, following, pose, i, 0b1111)


@njit
def _refit(tie, following, pose, i, use):
    """Gives piece i the pose that best joins it to its neighbours in some directions."""
    count, mx, my, gx, gy, along, across = 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for d in range(4):
        near = following[i, d]
        if near < 0 or not use >> d & 1:
            continue
        c, s, t = pose[near, 0], pose[near, 1], tie[i, d]
        # where the middle of the neighbour's edge is now
        x = c * t[2] - s * t[3] + pose[near, 2]
        y = s * t[2] + c * t[3] + pose[near, 3]
        along += c * t[4] - s * t[5] + t[0] * x + t[1] * y
        across += s * t[4] + c * t[5] + t[0] * y - t[1] * x
        mx, my, gx, gy, count = mx + t[0], my + t[1], gx + x, gy + y, count + 1
    if count:
        along -= (mx * gx + my * gy) / count
        across -= (mx * gy - my * gx) / count
        size = np.sqrt(along * along + across * across) + 1e-12
        c, s = along / size, across / size
        pose[i, 0], pose[i, 1] = c, s
        pose[i, 2], pose[i, 3] = (gx - c * mx + s * my) / count, (gy - s * mx - c * my) / count


@njit(nogil=True, cache=True)
def _boxes(outline, piece, pose):
    box = np.empty((len(piece), 4))
    for i in range(len(piece)):
        c, s, dx, dy = pose[i, 0], pose[i, 1], pose[i, 2], pose[i, 3]
        x0 = y0 = np.inf
        x1 = y1 = -np.inf
        for k in range(outline.shape[1]):
            x, y = outline[piece[i], k, 0], outline[piece[i], k, 1]
            u, v = c * x - s * y + dx, s * x + c * y + dy
            x0, y0, x1, y1 = min(x0, u), min(y0, v), max(x1, u), max(y1, v)
        box[i, 0], box[i, 1], box[i, 2], box[i, 3] = x0, y0, x1, y1
    return box
