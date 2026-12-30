# Puzzle solver

Solves an all-white jigsaw from photos of its pieces. There is no picture to go by, so it uses only the shape of the edges.

It has solved a real puzzle of 108 pieces and made-up ones of up to 2,000, with every piece in the right place. It runs on an NVIDIA graphics card if there is one, and otherwise on the CPU. Everything stays on your computer.

![The page while the solver's steps are played back](docs/solving.png)

1. [User guide](#1-user-guide)
2. [How the solver works](#2-how-the-solver-works)

## 1. User guide

### Install

You need [uv](https://docs.astral.sh/uv/), which fetches Python 3.12 and the libraries on the first run.

```
git clone https://github.com/lochungtin/puzzle-solver.git
cd puzzle-solver
uv run python -m web
```

The last command starts a small server and opens the page in your browser. Press Ctrl+C to stop it.

A graphics card is optional. It must be from NVIDIA, with the CUDA 12 toolkit installed. The first run on a computer takes a few seconds longer, because code is compiled.

### Take the photos

- One piece per photo, with the whole piece in view.
- A plain background that is darker than the piece.
- The same camera distance for every piece. A piece should be about 300 pixels wide, not counting the studs, because the solver's settings are made for that size.
- Pieces may lie at any angle, but all the same side up. So far, this was only tested by turning photos on the computer, not by photographing pieces at many angles.
- PNG, JPEG, WebP, BMP or TIFF. HEIC photos from an iPhone must be converted first.

To try it without your own photos, use the 108 pieces in `src/real/`.

### Solve in the browser

1. **Photos.** Choose files or a folder, or drop them on the page. Choosing again replaces the photos that are there, so always choose the whole set.
2. **Crop.** The page finds the piece in each photo, and crops only if the pieces fill a small part of the pictures. If a frame is in the wrong place, drag it over the piece. Your files are not changed.
3. **Threshold.** Everything brighter than this value counts as piece. Move the slider until the outlines follow the outer rim, or press **Find the best value**. The more joints match, the better.
4. **Solve.** The solver is usually done within seconds, so the page plays back its steps slowed down. You can pause, scrub, zoom and move around. Save the result as a picture, or as a list of places.

### If something goes wrong

| What you see | What to do |
|---|---|
| Photos that cannot be read | The page gives the reason under each one. Try another threshold, or fix the frame in the Crop step. |
| "Fit no rectangle", or a wrong grid | A photo is missing, or there are pieces of another puzzle among them. If the photos are right, fill in rows and columns under **Grid size**. |
| Only a few joints match | Change the threshold. With few matches, a complete result can still be wrong, and the page warns you. |
| Joints drawn in red | They are looser than usual. Look at those pieces: lint or a bent edge can cause it. |

### Solve on the command line

```
uv run python -m solver                 # the photos in src/real/
uv run python -m solver FOLDER          # your own photos, PNG only and not cropped for you
```

| Option | Use |
|---|---|
| `--threshold N` | the brightness that separates piece from background (45 if not given) |
| `--size ROWS COLS` | the grid size, if the solver cannot work it out |
| `--device gpu` or `cpu` | use only this one. The page has this option too. |
| `--out FOLDER` | where to write the results, instead of `out/` |

| Result | Content |
|---|---|
| `solution.png` | the finished puzzle |
| `solution.csv` | row, column and rotation of every piece |
| `pieces.png` | the corners and edges found on every piece |
| `report.json` | settings, timings and checks |

### Make a test puzzle

```
uv run python generate.py 1000       # 1,000 pieces, in the grid closest to a square: 25 × 40
uv run python generate.py 20 50      # 20 rows and 50 columns
```

This writes the photos to `src/synth1000/`, or whatever the number of pieces is, with the answer in `truth.json`. 1,000 pieces take about 300 MB, and git ignores these folders.

| Option | Use |
|---|---|
| `--seed N` | another number gives another puzzle of the same size |
| `--noise N` | how rough the outlines are, in pixels (0.7 if not given). At 2, even a small puzzle is hard. |
| `--replace` | write over a puzzle that is already there |

## 2. How the solver works

```
photo -> outline -> corners -> 4 edges -> compare edges -> assemble -> picture
```

### From photo to edges

1. **Outline.** The solver blurs the photo lightly and traces the line where the brightness crosses the threshold, more finely than whole pixels. The threshold is low on purpose: then the line follows the outer rim, and never jumps to the shaded side wall of the piece.
2. **Corners.** It looks for sharp turns in the outline and tries every set of four. The best set has sides that meet at about 90°, opposite sides of similar length, and studs and sockets near the middle of their sides.
3. **Edges.** It cuts the outline at the corners. An edge that hardly leaves the straight line is **flat**, one that bulges outward is a **stud**, and one that bulges inward is a **socket**.

The rotation of a piece is treated as unknown throughout. The corners give its tilt, and the quarter turn follows from how the pieces fit together.

### Comparing edges

Only a stud and a socket of similar length can be partners. For each such pair, the solver lays one edge on the other, shifts and turns it until it fits best (ICP, iterative closest point), and measures the gap that is left. In the real puzzle, true partners are typically 0.87 pixels apart, and the best wrong candidate 1.88.

The number of pairs grows with the square of the number of pieces. Large puzzles therefore start with a quicker comparison, dynamic time warping (DTW), which picks the 32 most similar candidates for each edge. Only those are measured exactly.

The result is a graph: edges are the nodes, and possible joints are the links. The most useful links are **mutual best matches**, where a stud and a socket each prefer the other to everything else. The page counts these as "joints that match". The count needs no answer key, so it also shows how good a threshold is.

### Assembling

The grid size follows from the number of pieces and flat edges. Then come up to four steps, each used only if there are pieces left over:

1. **Grow.** Every piece starts as its own island. The solver takes the mutual best matches, the most trustworthy first, and joins islands with them. A match is most trustworthy if it closes a 2×2 square with three others. A join must not break a rule: no two pieces in one place, studs only against sockets, flat edges only on the outside. This is Kruskal's spanning tree algorithm with checks on the shape.
2. **Fill.** For each gap, it compares the pieces that are left with all neighbours of the gap at once, and fills the clearest case first.
3. **Beam search.** It fills the grid line by line, and keeps the best few thousand partial grids at each step. If two of them used the same pieces and show the same open edges, they have the same future, so only the better one stays (dynamic programming).
4. **Repair.** It traces which joints could have caused the conflicts, takes the most suspicious ones apart, and assembles again, with many attempts side by side. The best attempt wins.

If many pieces are left over after growing, the beam search goes before filling. An easy puzzle needs only the first step.

If pieces are still left at the end, the solver says so and shows how far it got. "Solved" means that every piece has a place that breaks no rule. It is not proof: if the outlines are poor, similar pieces can still be swapped.

### Graphics card and CPU

Both follow the same steps and give the same answers up to rounding. These times are for the whole command on a Ryzen 5 3600 and an RTX 4060:

| Puzzle | CPU | Graphics card |
|---|---|---|
| Real, 108 pieces | 2.2 s | 1.6 s |
| Made-up, 500 pieces | 3.8 s | 2.2 s |
| Made-up, 2,000 pieces | 11.2 s | 4.6 s |
| Made-up, 2,000 pieces with rougher outlines | 24.9 s | 6.4 s |

[plan.md](plan.md) has the details: why each step works the way it does, all test results, the code layout and the known limits. Run the tests with `uv run pytest`.
