"""Stage 6c on the GPU: every partial grid is extended at the same time."""

import cupy as cp
import numpy as np

from ..board import border_at, borders
from .kernels import groups

# Layout of the argument shared by the kernels in beam.cu
_POINTERS = (
    "table kind rank offset first stop near border fits fit_start "
    "cost0 key0 holes0 right0 below0 used0 cost1 key1 holes1 right1 below1 used1 "
    "found_cost found_key found_state found_up found_slot table_key table_best "
    "found_count state_count lowest highest cut histogram trail_parent trail_up"
).split()
_NUMBERS = "width cols words keep limit table_mask missing".split()
_SHARED = np.dtype([(n, np.uint64) for n in _POINTERS] + [(n, np.int32) for n in _NUMBERS] + [("poor", np.float32)])
BUCKETS = 4096  # as in beam.cu


def beam(graph, rows, cols, missing, width):
    """The edge that faces up in each cell, row by row, or -1 for a hole. See assemble.beam."""
    run = graph.scores.run
    flat_sides, fits, fit_start = borders(graph.edges.kind)
    keep, steps, words = graph.settings.keep, rows * cols, groups(len(flat_sides), 4 * 32)
    limit = width * (2 * keep + 1)
    slots = 1 << int(np.ceil(np.log2(2 * limit)))
    i32, u32, u64, f32 = np.int32, np.uint32, np.uint64, np.float32
    arrays = {
        "table": graph.scores.table,
        "kind": cp.asarray(graph.kind, i32),
        "rank": cp.asarray(graph.rank, i32),
        "offset": cp.asarray(graph.offset, i32),
        "first": cp.asarray(graph.first, i32),
        "stop": cp.asarray(graph.stop, i32),
        "near": cp.asarray(graph.near, i32),
        "border": cp.asarray(flat_sides, i32),
        "fits": cp.asarray(fits, i32),
        "fit_start": cp.asarray(fit_start, i32),
        "found_cost": cp.empty(limit, f32),
        "found_key": cp.empty(limit, u64),
        "found_state": cp.empty(limit, i32),
        "found_up": cp.empty(limit, i32),
        "found_slot": cp.empty(limit, i32),
        "table_key": cp.zeros(slots, u64),
        "table_best": cp.full(slots, 2**64 - 1, u64),
        "found_count": cp.zeros(steps, u32),
        "state_count": cp.zeros(steps + 1, u32),
        "lowest": cp.full(steps, 2**32 - 1, u32),
        "highest": cp.zeros(steps, u32),
        "cut": cp.zeros(steps, u32),
        "histogram": cp.zeros(BUCKETS, u32),
        "trail_parent": cp.empty((steps, width), i32),
        "trail_up": cp.empty((steps, width), i32),
    }
    for half in "01":
        arrays |= {
            "cost" + half: cp.zeros(width, f32),
            "key" + half: cp.zeros(width, u64),
            "holes" + half: cp.zeros(width, i32),
            "right" + half: cp.full(width, -1, i32),
            "below" + half: cp.full((width, cols), -1, i32),
            "used" + half: cp.zeros((width, words), u32),
        }
    arrays["state_count"][0] = 1  # one empty grid to start from
    shared = np.zeros((), _SHARED)
    for name in _POINTERS:
        shared[name] = arrays[name].data.ptr
    for name, value in zip(_NUMBERS, (width, cols, words, keep, limit, slots - 1, missing)):
        shared[name] = value
    shared["poor"] = graph.poor
    shared = shared[()]

    for step in range(steps):
        r, c = divmod(step, cols)
        border = border_at(r, c, rows, cols)
        run.beam_extend(groups(limit, 256), 256, shared, step, r, c, border)
        # only an empty grid, or one with holes, can have a cell with no neighbours
        if step == 0 or (missing and (r == 0 or c == 0)) or missing > 1:
            choices = groups(fit_start[border + 1] - fit_start[border], 256)
            run.beam_begin((width if step else 1) * choices, 256, shared, step, r, c, border)
        run.beam_compare(groups(limit, 256), 256, shared, step)
        run.beam_cut(1, 256, shared, step)
        run.beam_keep(groups(limit, 256), 256, shared, step, c)
    path = cp.zeros(steps + 1, i32)
    run.beam_unwind(1, 32, shared, steps, path)
    filled, *ups = path.get().tolist()
    return ups[:filled]
