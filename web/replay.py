"""Turns what the solver did, step by step, into moves of pieces on a table.

While it works, the solver only knows where the pieces of a cluster lie relative to each other.
On the table a cluster is shown where most of its pieces belong in the finished puzzle, so that
clusters grow like islands and meet in the right place.

The result is a list of frames. Each may have:

    say      a stage that begins, with a number that goes with it
    move     [[piece, x, y, degrees clockwise], ...]: the middle of each piece on the table
    island   which cluster the moved pieces now belong to
    loose    pieces that go back to the edge of the table
    joint    [piece, side, piece, side]: the two sides that brought the clusters together
"""

from collections import Counter

import numpy as np

from solver.board import spin


class Stopped(Exception):
    """Nobody is waiting for the answer any more."""


class Recorder:
    """Give this to solve() as `watch`. Hands new stages on at once, and remembers everything."""

    def __init__(self, tell):
        self.tell = tell
        self.events = []

    def __call__(self, what, details):
        self.events.append((what, details))
        if what in ("grid", "grow", "fill", "beam", "repair"):
            self.tell(what, details)


class Table:
    """The pieces on the table: which cluster each is in, and where it is shown."""

    def __init__(self, solution, shapes, final):
        self.where = solution.spots
        self.final = final  # piece -> (x, y, degrees)
        self.tilt = shapes.tilt
        # the rows and columns are evenly spaced, as far as a rough guess goes
        self.pitch = float(shapes.edges.length.mean())
        self.zero = np.zeros(2)
        if final:
            cells = np.array([solution.spots[p][1::-1] for p in final])
            self.zero = (np.array([place[:2] for place in final.values()]) - self.pitch * cells).mean(0)
        self.spot = {}  # piece -> (row, col, turn) within its cluster
        self.home = {}  # piece -> number of its cluster
        self.pieces = {}  # number of a cluster -> set of pieces
        self.votes = {}  # number of a cluster -> how many pieces want it shifted in which way
        self.shift = {}  # number of a cluster -> the shift in use
        self.made = 0

    def new(self):
        """The number of a new, empty cluster."""
        self.made += 1
        self.pieces[self.made], self.votes[self.made], self.shift[self.made] = set(), Counter(), None
        return self.made

    def take_off(self, pieces):
        """Remove pieces from their clusters."""
        for p in pieces:
            home = self.home.pop(p, None)
            if home is not None:
                self.pieces[home].discard(p)
                self.votes[home].subtract([self._wish(p)])
                if not self.pieces[home]:
                    del self.pieces[home], self.votes[home], self.shift[home]

    def put(self, home, spots):
        """Put pieces in a cluster: {piece: spot in the cluster}. Returns the moves to show."""
        self.take_off(spots)
        for p, spot in spots.items():
            self.spot[p], self.home[p] = spot, home
            self.pieces[home].add(p)
            self.votes[home][self._wish(p)] += 1
        best = max((wish for wish in self.votes[home] if wish), key=self.votes[home].get, default=None)
        # a new majority moves the whole cluster
        moved = spots if best == self.shift[home] or len(self.pieces[home]) == len(spots) else sorted(self.pieces[home])
        self.shift[home] = best
        return [[p, *self._place(p, best)] for p in moved] if best else []

    def _wish(self, p):
        """The shift that would bring this piece to its place in the finished puzzle."""
        if p not in self.where:
            return None
        (row, col, turn), (want_row, want_col, want_turn) = self.spot[p], self.where[p]
        k = (want_turn - turn) % 4
        row, col = spin(row, col, k)
        return k, want_row - row, want_col - col

    def _place(self, p, shift):
        row, col, turn = self.spot[p]
        row, col = spin(row, col, shift[0])
        row, col, turn = row + shift[1], col + shift[2], (turn + shift[0]) % 4
        if self.where.get(p) == (row, col, turn):
            return self.final[p]
        x, y = self.zero + self.pitch * np.array([col, row])
        return round(float(x), 1), round(float(y), 1), round(90 * turn - float(self.tilt[p]), 2)


def replay(events, solution, shapes, final):
    """The frames. `final` is {piece: (x, y, degrees)} for the pieces of the finished puzzle."""
    table, frames = Table(solution, shapes, final), []

    def start_over():
        frames.append({"loose": sorted(table.home)})
        table.take_off(list(table.home))

    for what, details in events:
        if what in ("grow", "fill", "beam", "repair"):
            if what == "repair" and details and frames and frames[-1].get("say", [""])[0] == "repair":
                frames.pop()  # only the latest count matters
            frames.append({"say": [what, details]})
        elif what == "join":
            a, b, moves = details
            host = a // 4
            home = table.home.get(host)
            spots = {p: (row, col, turn) for p, row, col, turn in moves}
            if home is None:
                home = table.new()
                spots = {host: (0, 0, 0)} | spots
            frames.append({"joint": [host, a % 4, b // 4, b % 4], "island": home, "move": table.put(home, spots)})
        elif what == "split":
            frames.append({"loose": sorted(details)})
            table.take_off(details)
        elif what == "order":
            start_over()
            home = table.new()
            # Placed together, so that the whole grid is shifted the right way from the first piece on
            for move in table.put(home, details):
                frames.append({"island": home, "move": [move]})
        elif what == "layout":
            loose = sorted(set(table.home) - set(details))
            table.take_off(list(table.home))
            home = table.new()
            frames.append({"loose": loose, "island": home, "move": table.put(home, details)})
    frames.append({
        "say": ["done", len(final)],
        "loose": sorted(solution.unplaced),
        "island": 0,
        "move": [[p, *place] for p, place in final.items()],
    })  # fmt: skip
    return frames
