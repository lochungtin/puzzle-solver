"""Made-up puzzles of any size, cut in the same style as the real one.

A puzzle can be used as bare outlines, or as photos on disk:

    python tests/synthetic.py FOLDER ROWS COLS [--noise 0.7] [--seed 1]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

SIDE = 290.0


def resample(points, n):
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.r_[0.0, np.cumsum(step)]
    at = np.linspace(0.0, along[-1], n)
    return np.c_[np.interp(at, along, points[:, 0]), np.interp(at, along, points[:, 1])]


def _knob(start, stop, rng):
    """A joint from start to stop with a stud on its left-hand or right-hand side."""
    chord = stop - start
    length = np.hypot(*chord)
    along = chord / length
    away = np.array([along[1], -along[0]]) * rng.choice((-1, 1))
    mid = length * rng.uniform(0.42, 0.58)
    ball, tall = rng.uniform(34, 42), rng.uniform(72, 112)
    neck, lean = ball - rng.uniform(7, 13), rng.uniform(-8, 8)
    dip = rng.uniform(-8, 8, 2)
    around = np.radians(np.linspace(205, -25, 24))
    head = np.c_[mid + lean + ball * np.cos(around), tall - ball + ball * np.sin(around)]
    left = [(0, 0), (0.5 * (mid - neck), dip[0]), (mid - neck, 0)]
    right = [(mid + neck, 0), (length - 0.5 * (length - mid - neck), dip[1]), (length, 0)]
    path = resample(np.concatenate([left, head, right]), 400)
    # soften the joins; extending each end by its mirror image keeps the ends in place
    longer = np.r_[2 * path[0] - path[40:0:-1], path, 2 * path[-1] - path[-2:-42:-1]]
    curve = resample(gaussian_filter1d(longer, 7, axis=0)[40:-40], 240)
    return start + curve[:, :1] * along + curve[:, 1:] * away


def _gap(a, b):
    """Smallest distance between two joints, leaving out their ends."""
    return np.hypot(*(a[30:-30:3, None] - b[None, 30:-30:3]).transpose(2, 0, 1)).min()


def wobble(n, size, rng):
    """Smooth random error, as left by a slightly wrong outline."""
    t = np.arange(n) / n * 2 * np.pi * np.arange(3, 30)[:, None]
    waves = np.concatenate([np.cos(t), np.sin(t)])
    return (rng.normal(size=(2, len(waves))) @ waves).T * size / np.sqrt(27)


def cut(rows, cols, seed=0, noise=0.4):
    """(outlines, cells): each piece's outline in pixels and its true (row, col).

    Pieces come shuffled, turned to random angles and with random starting points.
    """
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(np.arange(cols + 1.0), np.arange(rows + 1.0)), -1) * SIDE
    shift = rng.uniform(-22, 22, grid.shape)
    shift[[0, -1], :, 1] = 0
    shift[:, [0, -1], 0] = 0
    grid += shift

    def joint(a, b, border):
        return resample(np.array([a, b]), 240) if border else _knob(a, b, rng)

    across = [[joint(grid[r, c], grid[r, c + 1], r in (0, rows)) for c in range(cols)] for r in range(rows + 1)]
    down = [[joint(grid[r, c], grid[r + 1, c], c in (0, cols)) for c in range(cols + 1)] for r in range(rows)]
    # Two sockets that nearly meet would cut a corner off their piece: redraw one.
    for r, c in np.ndindex(rows, cols):
        for side in (c, c + 1):
            while side not in (0, cols) and min(_gap(down[r][side], across[k][c]) for k in (r, r + 1)) < 16:
                down[r][side] = joint(grid[r, side], grid[r + 1, side], False)

    outlines, cells = [], []
    for cell in rng.permutation(rows * cols):
        r, c = divmod(int(cell), cols)
        loop = [across[r][c], down[r][c + 1], across[r + 1][c][::-1], down[r][c][::-1]]
        outline = np.concatenate([part[:-1] for part in loop])
        angle = rng.uniform(0, 2 * np.pi)
        spin = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        outline = np.roll(outline, rng.integers(len(outline)), axis=0) @ spin.T
        outlines.append(outline + wobble(len(outline), noise, rng))
        cells.append((r, c))
    return outlines, cells


def photograph(outline, size, seed):
    """A photo-like image whose edge at the solver's threshold lies on the outline."""
    middle = (outline.min(0) + outline.max(0)) / 2
    fine = (outline - middle + size / 2) * 4 - 0.5 + 2
    mask = np.zeros((4 * size, 4 * size), np.uint8)
    cv2.fillPoly(mask, [np.round(fine * 256).astype(np.int32)], 255, cv2.LINE_8, 8)
    cover = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    cover = cv2.GaussianBlur(cover, (0, 0), 0.8)
    # half-covered pixels come out at 45, the solver's threshold: dark rim, light face
    light = 20 + 185 * cover**2.89
    grain = np.random.default_rng(seed).normal(0, 0.7, (size, size)).astype(np.float32)
    gray = np.clip(light + grain, 0, 255)
    tint = np.array([1.0, 0.99, 0.97], np.float32)  # a slightly warm white
    return np.clip(gray[..., None] * tint, 0, 255).astype(np.uint8)


def save_photos(folder, rows, cols, seed=1, noise=0.7, size=576):
    """Write one PNG per piece, plus truth.json with each piece's cell."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    outlines, cells = cut(rows, cols, seed, noise)
    digits = len(str(len(outlines) - 1))
    names = [f"{i:0{digits}d}" for i in range(len(outlines))]

    def save(i):
        ok, data = cv2.imencode(".png", photograph(outlines[i], size, i))
        assert ok
        data.tofile(str(folder / f"{names[i]}.png"))

    with ThreadPoolExecutor() as pool:
        list(pool.map(save, range(len(outlines))))
    truth = {"rows": rows, "cols": cols, "cells": dict(zip(names, cells))}
    (folder / "truth.json").write_text(json.dumps(truth), encoding="utf-8")


def share_correct(joints, cells):
    """Share of the true joints between neighbours that a list of joints contains."""
    where = {tuple(cell): p for p, cell in enumerate(cells)}
    want = set()
    for (r, c), p in where.items():
        for near in ((r + 1, c), (r, c + 1)):
            if near in where:
                want.add(frozenset((p, where[near])))
    got = {frozenset((a // 4, b // 4)) for a, b, *_ in joints}
    return len(got & want) / len(want)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write photos of a made-up puzzle.")
    parser.add_argument("folder")
    parser.add_argument("rows", type=int)
    parser.add_argument("cols", type=int)
    parser.add_argument("--noise", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    save_photos(args.folder, args.rows, args.cols, args.seed, args.noise)
