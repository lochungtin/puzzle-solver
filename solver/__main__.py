"""python -m solver [images] [--out out] [--device auto|gpu|cpu]"""

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .assemble import solve
from .device import NoGPU, brief, start
from .load import read_batches
from .match import MatchGraph
from .png import write_png
from .render import piece_sheet, solution_picture
from .settings import Settings
from .shapes import KIND_NAMES, read_shapes


class Clock:
    """Adds up the time spent on each stage."""

    def __init__(self):
        self.times, self.last = {}, time.perf_counter()

    def lap(self, stage):
        now = time.perf_counter()
        self.times[stage] = self.times.get(stage, 0) + now - self.last
        self.last = now


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solver", description="Solve a jigsaw from photos of its pieces.")
    parser.add_argument("images", nargs="?", default="src/real", help="folder of PNG photos, one piece each")
    parser.add_argument("--out", default="out", help="folder for the results")
    parser.add_argument("--size", nargs=2, type=int, metavar=("ROWS", "COLS"), help="grid size, if known")
    parser.add_argument("--threshold", type=float, help="grey level separating piece from background")
    parser.add_argument("--search", choices=("auto", "full", "fast"), default="auto", help="how to find candidate joints")
    parser.add_argument(
        "--device", choices=("auto", "gpu", "cpu"), default="auto",
        help="what to run on; auto takes the GPU if there is a usable one, else the CPU",
    )  # fmt: skip
    args = parser.parse_args(argv)
    settings = Settings()
    if args.threshold is not None:
        settings = replace(settings, threshold=args.threshold)

    clock = Clock()
    try:
        engine, device = start("cpu" if args.device == "cpu" else "gpu", settings)
    except NoGPU as reason:
        if args.device == "gpu":
            sys.exit(f"The GPU cannot be used: {reason}")
        print(f"Using the CPU, because the GPU cannot be used: {reason}")
        engine, device = start("cpu", settings)
    try:
        return run(args, settings, engine, device, clock)
    except engine.Trouble as error:
        if args.device == "gpu":
            raise
        print(f"The GPU gave up, so starting again on the CPU. {brief(error)}")
    clock.lap("gpu_attempt")
    clock.times = {"gpu_attempt": sum(clock.times.values())}
    return run(args, settings, *start("cpu", settings), clock)


def run(args, settings, engine, device, clock):
    clock.lap("start")

    def timed(batches):
        for batch in batches:
            clock.lap("read")  # only the time spent waiting for the decoder
            yield batch
            engine.wait()
            clock.lap("outlines_and_edges")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gallery = engine.Gallery(settings)
    shapes = read_shapes(timed(read_batches(args.images)), settings, engine, gallery)
    engine.wait()
    clock.lap("outlines_and_edges")
    write_png(out / "pieces.png", piece_sheet(gallery))
    clock.lap("piece_sheet")
    graph = MatchGraph(shapes.edges, settings, engine, args.search)
    clock.lap("matching")
    solution = solve(graph, args.size)
    clock.lap("assembly")

    with open(out / "solution.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["piece", "row", "col", "quarter_turns_cw", "degrees_cw"])
        for p, (r, c, t) in sorted(solution.spots.items(), key=lambda kv: kv[1]):
            writer.writerow([shapes.names[p], r, c, t, round((90 * t - float(shapes.tilt[p])) % 360, 2)])
    write_png(out / "solution.png", solution_picture(solution, shapes, gallery, 2 * graph.typical))
    clock.lap("picture")

    costs = np.array([cost for *_, cost in solution.joints] or [0.0])
    unsure = np.argsort(shapes.margin)[:3].tolist()
    report = {
        "complete": solution.complete,
        "device": device,
        "grid": [solution.rows, solution.cols],
        "pieces": len(shapes),
        "missing_from_grid": solution.missing,
        "unplaced": [shapes.names[p] for p in solution.unplaced],
        "method": solution.method,
        "assembly": solution.log,
        "edge_kinds": {name: int((shapes.edges.kind == k).sum()) for k, name in enumerate(KIND_NAMES)},
        "matching": graph.stats,
        "joint_cost_px": {
            "typical": round(float(np.median(costs)), 3),
            "worst": round(float(costs.max()), 3),
            "refused_above": round(graph.poor, 3),
        },
        "least_certain_corners": {shapes.names[p]: round(float(shapes.margin[p]), 3) for p in unsure},
        "seconds": {stage: round(seconds, 4) for stage, seconds in clock.times.items()},
        "settings": asdict(settings),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    state = "Solved" if solution.complete else "NOT solved"
    print(f"{state}: {len(solution.spots)} of {len(shapes)} pieces placed in {solution.rows}x{solution.cols} ({solution.method})")
    print(f"Joint gap: typical {np.median(costs):.2f} px, worst {costs.max():.2f} px")
    print(f"Time: {sum(clock.times.values()):.2f} s on the {device}. Results in {out}")
    return 0 if solution.complete else 1


if __name__ == "__main__":
    sys.exit(main())
