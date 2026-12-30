"""python -m solver [images] [--out out]"""

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .assemble import solve
from .edges import KIND_NAMES, make_edges
from .load import load_images, pieces_from_images, write_image
from .match import MatchGraph
from .render import piece_sheet, solution_picture
from .settings import Settings


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solver", description="Solve a jigsaw from photos of its pieces.")
    parser.add_argument("images", nargs="?", default="src", help="folder of PNG photos, one piece each")
    parser.add_argument("--out", default="out", help="folder for the results")
    parser.add_argument("--size", nargs=2, type=int, metavar=("ROWS", "COLS"), help="grid size, if known")
    parser.add_argument("--threshold", type=float, help="grey level separating piece from background")
    parser.add_argument("--search", choices=("auto", "full", "fast"), default="auto", help="how to find candidate joints")
    args = parser.parse_args(argv)

    settings = Settings()
    if args.threshold is not None:
        settings = replace(settings, threshold=args.threshold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    times, clock = {}, time.perf_counter()

    def lap(name):
        nonlocal clock
        now = time.perf_counter()
        times[name], clock = round(now - clock, 2), now

    images = load_images(args.images)
    lap("read")
    pieces = pieces_from_images(images, settings)
    edges = make_edges(pieces, settings)
    lap("outlines_and_edges")
    write_image(out / "pieces.png", piece_sheet(pieces, images))
    lap("piece_sheet")
    graph = MatchGraph(edges, settings, args.search)
    lap("matching")
    solution = solve(graph, args.size)
    lap("assembly")

    with open(out / "solution.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["piece", "row", "col", "quarter_turns_cw", "degrees_cw"])
        for p, (r, c, t) in sorted(solution.spots.items(), key=lambda kv: kv[1]):
            writer.writerow([pieces[p].name, r, c, t, round((90 * t - pieces[p].tilt) % 360, 2)])
    write_image(out / "solution.png", solution_picture(solution, pieces, images, edges, 2 * graph.typical))
    lap("picture")

    costs = np.array([cost for *_, cost in solution.joints] or [0.0])
    unsure = sorted(pieces, key=lambda p: p.margin)[:3]
    report = {
        "complete": solution.complete,
        "grid": [solution.rows, solution.cols],
        "pieces": len(pieces),
        "missing_from_grid": solution.missing,
        "unplaced": [pieces[p].name for p in solution.unplaced],
        "method": solution.method,
        "assembly": solution.log,
        "edge_kinds": {name: int((edges.kind == k).sum()) for k, name in enumerate(KIND_NAMES)},
        "matching": graph.stats,
        "joint_cost_px": {
            "typical": round(float(np.median(costs)), 3),
            "worst": round(float(costs.max()), 3),
            "refused_above": round(graph.poor, 3),
        },
        "least_certain_corners": {p.name: round(p.margin, 3) for p in unsure},
        "seconds": times,
        "settings": asdict(settings),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    state = "Solved" if solution.complete else "NOT solved"
    print(f"{state}: {len(solution.spots)} of {len(pieces)} pieces placed in {solution.rows}x{solution.cols} ({solution.method})")
    print(f"Joint gap: typical {np.median(costs):.2f} px, worst {costs.max():.2f} px")
    print(f"Time: {sum(times.values()):.1f} s. Results in {out}")
    return 0 if solution.complete else 1


if __name__ == "__main__":
    sys.exit(main())
