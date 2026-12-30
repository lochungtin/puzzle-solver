"""Stage 7 on the GPU: the drawing, and the exact places of the pieces."""

import cupy as cp
import numpy as np

from ..render import GAP, TILE
from .kernels import groups, kernels


class Gallery:
    """Small pictures of each piece, made while its photo is on the GPU anyway."""

    def __init__(self, settings):
        self.run = kernels(settings)
        self.names = []
        self.tiles = []  # one array per batch of photos: (pieces, TILE, TILE, 3)
        self.cutouts = []  # one tuple per batch: (first piece, cutouts, origins)

    def add(self, photos, shapes):
        photos, shape = photos
        count, (tall, wide) = len(shapes), photos.shape[1:3]
        outline, corner = cp.asarray(shapes.outline), cp.asarray(shapes.corner, np.int32)
        nearest = cp.full((count, TILE, TILE), 2**32 - 1, np.uint32)
        self.run.trace_sides(count, 256, outline, corner, shape, nearest)
        tiles = cp.empty((count, TILE, TILE, 3), np.uint8)
        pixels = count * TILE * TILE
        self.run.draw_tiles(
            groups(pixels, 256), 256, photos, shape, tall, wide, outline, corner, nearest, pixels, tiles
        )

        box = self.boxes(outline, np.arange(count), np.tile([1, 0, 0, 0], (count, 1)))
        origin = np.floor(box[:, :2]) - 2
        side = int(np.ceil((box[:, 2:] - origin).max() / 2)) + 2
        cover = cp.zeros((count, side, side + 1), np.float32)
        cutouts = cp.empty((count, side, side, 4), np.uint8)
        origin = cp.asarray(origin, np.float32)
        self.run.cover_outline(count, 256, outline, origin, side, cover)
        rows = count * side
        self.run.cut_out(groups(rows, 128), 128, photos, shape, tall, wide, origin, side, rows, cover, cutouts)

        self.tiles.append(tiles)
        self.cutouts.append((len(self.names), cutouts, origin))
        self.names += shapes.names

    def sheet(self, across):
        """The tiles side by side, `across` to a row."""
        tiles = cp.concatenate(self.tiles)
        count, pitch = len(tiles), TILE + GAP
        down = groups(count, across)
        sheet = cp.zeros((down * across, pitch, pitch, 3), np.uint8)
        sheet[:count, :TILE, :TILE] = tiles
        sheet = sheet.reshape(down, across, pitch, pitch, 3).transpose(0, 2, 1, 3, 4)
        return cp.ascontiguousarray(sheet.reshape(down * pitch, across * pitch, 3)).get()

    def settle(self, curve, mine, other, following, cell, pose, sweeps):
        """The poses after fitting the pieces to their neighbours. See render.lay_out."""
        diagonals = int(cell.sum(1).max()) + 1
        mine, other, following, cell = (cp.asarray(x, np.int32) for x in (mine, other, following, cell))
        curve, pose = cp.asarray(curve, np.float32), cp.asarray(pose, np.float32)
        tie = cp.empty((len(cell), 4, 6), np.float32)
        self.run.tie_joints(len(cell), 128, curve, mine, other, mine.size, tie)
        self.run.lay_out(1, 256, cell, tie, following, len(cell), diagonals, sweeps, pose)
        return pose.get()

    def boxes(self, outline, piece, pose):
        """Lowest x and y, then highest x and y, of each piece in its pose."""
        box = cp.empty((len(piece), 4), np.float32)
        piece, pose = cp.asarray(piece, np.int32), cp.asarray(pose, np.float32)
        self.run.find_boxes(len(piece), 32, cp.asarray(outline), piece, pose, box)
        return box.get()

    def paste(self, piece, pose, box, scale, shape, blank):
        """A picture of the given shape with the pieces in their poses. `box` is in its pixels."""
        tall, wide = shape
        corner = np.floor(box[:, :2]).astype(np.int32) - 1
        size = int(np.ceil((box[:, 2:] - corner).max())) + 2
        canvas = cp.zeros(shape, np.uint64)
        blocks = groups(size * size, 256)
        for start, cutouts, origin in self.cutouts:
            here = np.where((piece >= start) & (piece < start + len(cutouts)))[0]
            self.run.paste(
                len(here) * blocks, 256, cutouts, origin, cutouts.shape[1], cp.asarray(piece[here] - start, np.int32),
                cp.asarray(pose[here], np.float32), cp.asarray(corner[here]), size, scale, tall, wide, canvas,
            )  # fmt: skip
        picture = cp.empty((tall, wide, 3), np.uint8)
        self.run.finish(groups(tall * wide, 256), 256, canvas, blank, tall * wide, picture)
        return picture.get()
