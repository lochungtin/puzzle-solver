"""Compare a solution with key.csv. This is the only file that reads the key.

Photo number n belongs in row n % 9 from the top and column 11 - n // 9 from the
left. key.csv also records how many quarter turns clockwise each image was given, so
a correct solution undoes that turn. A blank puzzle looks the same upside down, so
the solution may also match after half a turn.
"""

import argparse
import csv
import sys


def read(path):
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def truth(key_rows, rows=9, cols=12):
    spots = {}
    for line in key_rows:
        n = int(line["ordered"])
        spots[line["scrambled"]] = (n % rows, cols - 1 - n // rows, -int(line["quarter_turns_cw"]) % 4)
    return spots


def half_turn(spots, rows=9, cols=12):
    return {p: (rows - 1 - r, cols - 1 - c, (t + 2) % 4) for p, (r, c, t) in spots.items()}


def joints(spots):
    """Every touching pair as a set of (piece, side) pairs; independent of position."""
    at = {(r, c): (p, t) for p, (r, c, t) in spots.items()}
    found = set()
    for (r, c), (p, t) in at.items():
        for d, near in ((1, (r, c + 1)), (2, (r + 1, c))):
            if near in at:
                q, u = at[near]
                found.add(frozenset({(p, (d - t) % 4), (q, (d + 2 - u) % 4)}))
    return found


def compare(found, right):
    """(pieces right, of, joints right, of), using the better of the two half turns."""
    placed = max(
        sum(found.get(p) == spot for p, spot in version.items())
        for version in (right, half_turn(right))
    )
    want = joints(right)
    return placed, len(right), len(joints(found) & want), len(want)


def main():
    parser = argparse.ArgumentParser(description="Score a solution against the key.")
    parser.add_argument("solution", nargs="?", default="out/solution.csv")
    parser.add_argument("--key", default="key.csv")
    args = parser.parse_args()
    found = {
        line["piece"]: (int(line["row"]), int(line["col"]), int(line["quarter_turns_cw"]))
        for line in read(args.solution)
    }
    placed, pieces, joined, joint_count = compare(found, truth(read(args.key)))
    print(f"Pieces in the right cell and rotation: {placed} of {pieces}")
    print(f"Correct joints: {joined} of {joint_count}")
    return 0 if placed == pieces else 1


if __name__ == "__main__":
    sys.exit(main())
