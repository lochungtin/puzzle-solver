"""Write photos of a made-up puzzle to src/synth<number of pieces>/, with the answer in truth.json.

    uv run python generate.py 1000      1,000 pieces, in the grid closest to a square: 25 x 40
    uv run python generate.py 20 50     20 rows and 50 columns
"""

import argparse
import sys
import time
from math import isqrt
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "tests"))
from synthetic import save_photos

LONGEST = 3  # times as long as wide: no grid is made longer than this from a number of pieces


def best_grid(pieces):
    """(rows, cols) of the grid closest to a square, or None if they are all too long or too thin."""
    rows = next((r for r in range(isqrt(max(pieces, 0)), 1, -1) if pieces % r == 0), None)
    return (rows, pieces // rows) if rows and pieces <= LONGEST * rows * rows else None


def grid(numbers):
    """(rows, cols) for the numbers given: either how many pieces, or rows and columns."""
    if len(numbers) == 2:
        if min(numbers) < 2:
            raise ValueError("A puzzle needs at least 2 rows and 2 columns.")
        return tuple(numbers)
    if len(numbers) != 1:
        raise ValueError("Give the number of pieces, or rows and columns.")
    pieces = numbers[0]
    if pieces < 4:
        raise ValueError("A puzzle needs at least 4 pieces.")
    if found := best_grid(pieces):
        return found
    near = [next(n for n in way if best_grid(n)) for way in (range(pieces, 3, -1), range(pieces, 2 * pieces + 4))]
    choice = " or ".join(f"{n} ({r} x {c})" for n in near for r, c in [best_grid(n)])
    raise ValueError(f"{pieces} pieces do not make a good rectangle. Try {choice}, or give rows and columns.")


def main(argv=None, src=ROOT / "src"):
    parser = argparse.ArgumentParser(prog="generate.py", description="Write photos of a made-up puzzle to src/synth<pieces>/.")
    parser.add_argument("numbers", nargs="+", type=int, metavar="N", help="the number of pieces, or rows and columns")
    parser.add_argument("--seed", type=int, default=1, help="another number gives another puzzle of the same size (default 1)")
    parser.add_argument("--noise", type=float, default=0.7, help="how rough the outlines are, in pixels (default 0.7)")
    parser.add_argument("--replace", action="store_true", help="write over a puzzle that is already there")
    args = parser.parse_args(argv)
    try:
        rows, cols = grid(args.numbers)
    except ValueError as error:
        parser.error(str(error))
    folder = src / f"synth{rows * cols}"
    if folder.exists() and not args.replace:
        parser.error(f"{folder} is already there. Use --replace to write over it.")

    print(f"Making {rows * cols:,} pieces, {rows} x {cols}. This takes about {0.3 * rows * cols:,.0f} MB.", flush=True)
    began = time.perf_counter()
    save_photos(folder, rows, cols, args.seed, args.noise)
    print(f"Written to {folder} in {time.perf_counter() - began:.0f} s.")


if __name__ == "__main__":
    main()
