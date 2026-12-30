# Puzzle solver plan

Solve a 108-piece, all-white jigsaw from photos, using only the shape of the pieces.

**Status:** built and working. This branch, `cpu-parallel`, is the CPU version from `main` with the photo and picture steps spread over all CPU cores. It places all 108 pieces correctly, with every rotation recovered, in 2.4 seconds instead of 4.2. See [Results](#7-results) and [Speed](#8-speed-against-main).

```
uv run python -m solver     # solve src/, write the answer to out/
uv run python score.py      # compare the answer with key.csv
uv run pytest               # run the tests
```

## 1. Summary

388 of the 390 stud and socket edges rank their true partner first, and the other 2 rank it second. That is enough to assemble the whole puzzle.

The pipeline follows the original idea, with four changes that early tests pointed to:

| Original idea | Change | Why |
|---|---|---|
| Threshold, then Canny | Use a fixed low threshold for the outline, with no Canny step | Canny broke each image into 9 to 36 separate fragments. The threshold gives one closed outline. |
| Automatic (Otsu) threshold | Use a fixed threshold of about 45 | Otsu picks about 112, close to the grey of the pieces' side wall, so the outline jumps between two edges. This was the largest source of error. |
| DTW as the edge score | Align the two edges first, then score by closest-point distance. Large puzzles use DTW to pick the candidates. | DTW works after alignment (98.2% ranked first), but closest-point is slightly better (99.5%). DTW on angles alone fails (4 to 24%). |
| DP and graphs to speed up matching | Kept for large puzzles, and used to assemble puzzles of any size | At 108 pieces, scoring every pair is already fast. The number of pairs grows with the square of the piece count, so it matters for larger puzzles. |

### What is different from `main`

| Step | `main` | This branch |
|---|---|---|
| Reading photos | all of them first | in the background, while the ones before are worked on |
| Outlines, corners, edges | one piece at a time, on one core | compiled, one photo on each core |
| Pictures | drawn piece by piece, on one core | one piece on each core |
| Writing PNG files | one core | all cores |
| Beam direction | rows along the long side | rows along the short side, which leaves fewer open edges to keep track of |

Matching already used all cores. Growing, filling and repair are unchanged and use one core.

## 2. The data

- `src/000.png` to `src/107.png`: 528×528 crops, one white piece each on a dark background, in scrambled order.
- Each image was also given a random quarter turn (0, 90, 180 or 270 degrees, 27 images each). Quarter turns move pixels without changing them, so nothing was lost.
- `key.csv`: maps each scrambled number to its original photo order and records its quarter turn. Used for scoring only.
- `src/raw/`: the original photos. The solver must not read these, because their timestamps give away the order.

What the tests found:

| Property | Value |
|---|---|
| Piece types | 4 corners, 34 border pieces, 70 interior pieces |
| Edge types | 195 studs, 195 sockets, 42 flat |
| Grid | 12×9 |
| Side length, corner to corner | about 223 to 357 px |
| Stud height | about 66 to 119 px |
| Tilt, apart from the quarter turns | -10.6° to +9.5° |

The solver can work out the grid size itself. There are 38 pieces on the border, so rows + columns = 21, and rows × columns = 108, which only fits 12×9.

### What the solver is not allowed to use

1. **`key.csv` or the raw filenames**, except in the scoring step.
2. **Rotation.** The solver treats every piece's rotation as unknown and recovers it.

## 3. Pipeline

```
image -> outline -> 4 corners -> 4 edges -> edge curves -> pair scores -> assembly -> picture + score
           (1)         (2)         (3)         (4)            (5)           (6)          (7)
```

`out/pieces.png` shows the corners and edges found on every piece, so a bad piece can be traced to the stage that broke it.

### Stage 1: Outline

1. Convert to grey and apply a light 3×3 blur.
2. Trace the outline at grey level 45 with sub-pixel precision (marching squares). Keep the longest loop.
3. Resample to 1,200 evenly spaced points and smooth lightly (sigma 1.5 points).
4. Make every outline run clockwise.

**Why the threshold matters.** The background is about 20 and the top face about 200, but the side wall is also visible at about 140, on the left and bottom of each piece as originally photographed. A cut near 112 sometimes follows the face and sometimes the wall. A cut at 45 always follows the outer rim.

| Threshold | Edges ranking their true partner first |
|---|---|
| Otsu, about 112 | 41 to 43% (74% with a 3 px outline correction) |
| 80 | 96% (with a 1 px correction) |
| 55 | 99.7% (with a 0.5 px correction) |
| **45** | **99.5% (no correction)** |
| 35 | 97% |

The Otsu row used an earlier, slightly rougher version of the outline code. Start at 45, because it needs no correction.

**Check:** exactly one large outline per image, not touching the image border.

### Stage 2: Corners and rotation

Corners come before rotation, because the corners are what define the rotation.

1. Measure how sharply the outline turns at each point, looking 14 points either way.
2. Keep local peaks above 45° as candidates (7 to 15 per piece in testing).
3. Try every set of 4 candidates and score it on:
   - sides that meet at close to 90° and opposite sides of similar length
   - sharp turns at all four points
   - edge ends that stay close to the straight line between corners
   - a stud or socket tip near the middle of its side
4. Keep the best set.
5. Take the average angle of the four sides and rotate by it, so studs face up, down, left or right.

Rotate the outline **coordinates**, not the image. Resampling pixels would blur the edge that all the later stages depend on.

This leaves four possible orientations per piece. Assembly resolves that.

The gap between the best and second-best set of corners is the piece's *corner margin*. `out/report.json` lists the three least certain pieces.

**Known trap:** a simpler score without the last two criteria put corners in the wrong place at threshold 45, and an edge with bad corners cannot be matched at all.

**Check:** 4 corners on all 108 pieces, plus a contact sheet to inspect by eye.

### Stage 3: Split and label the edges

Cut the outline at the corners into 4 edges, then measure how far each strays from the straight line between its corners:

- under 22 px: **flat** (the largest seen was about 4 px)
- outward: **stud**
- inward: **socket** (the smallest stud or socket seen was about 66 px)

**Check:** the number of studs equals the number of sockets, exactly 4 pieces have two flat edges, and those two edges are adjacent.

### Stage 4: Edge curves

1. Resample each edge to 128 points, evenly spaced along its length.
2. Reverse the direction of the sockets, so a stud and its socket trace the same path.
3. Store the points in pixels. Do not scale edges to a common length, because size helps tell them apart.
4. Also store the corner-to-corner length and the stud height for quick filtering.

### Stage 5: Score every pair

Only compare studs with sockets: 195 × 195 = 38,025 pairs. The score ignores which way each piece is turned, so this already covers every rotation.

**Scoring one pair**

1. **Align.** Find the best rotation and shift, with no scaling. Refine it 4 times by matching each point to the closest place on the other curve (ICP, iterative closest point).
2. **Score.** Take the RMS distance between the curves, measured in both directions.

**Choosing which pairs to score**

Only pairs whose corner-to-corner lengths are within 10 px become candidates. That keeps 27% of pairs, and true partners differed by at most 6.2 px.

- **Small puzzles** (up to 250,000 candidate pairs) score every candidate.
- **Large puzzles** first use DTW to find the 32 nearest candidates for each edge, and only score those. DTW is the dynamic programming step. It takes three shortcuts that do not change its answer:
  - a quick lower bound (LB_Keogh) for each candidate, visited from lowest to highest
  - stopping the search once no later candidate can win
  - abandoning a DTW run as soon as it is worse than the 32nd best so far

The result is a sparse graph: edges of pieces are nodes, and scored joints are links.

Early test results at threshold 45 with no correction. A *mutual best match* is a stud and socket that each pick the other as their best option; 195 is the maximum.

| Method | True partner ranked first | Worst rank | Mutual best matches (correct / found) |
|---|---|---|---|
| **Closest-point after ICP** | **99.5%** | **2** | **193 / 193** |
| DTW on points, after a single alignment | 98.2% | 11 | 190 / 190 |
| DTW on points, after ICP | 98.2% | 3 | 188 / 189 |
| DTW on points, lined up by corners only | 83.3% | 43 | 151 / 157 |
| Turning angle, no warping | 92.1% | 67 | 174 / 174 |
| DTW on turning angle, slight warping | 24.4% | 101 | 17 / 55 |
| DTW on turning angle, free warping | 4.1% | 183 | 0 / 34 |

**Why DTW needs care.** DTW stretches one curve to fit another. All the studs here have a similar shape and differ mainly in position, width and height. Free stretching removes exactly those differences, so wrong pairs look as good as right ones.

**How tight the margin is.** A true pair typically scores 0.87 px and the best wrong candidate 1.88 px. The two ranges overlap slightly, so no fixed cutoff is safe. Use a *confidence* instead: the second-best score divided by the best score, taking the lower value from the two edges.

**Check:** `out/report.json` gives the number of mutual best matches. It rose and fell with accuracy in these tests and needs no answer key, so it can also be used to tune the threshold on a new puzzle.

### Stage 6: Assemble

Four steps, each used only if the one before leaves pieces over. This puzzle needs only the first.

**6a. Grow clusters**

1. Start with every piece as its own cluster, storing `(row, column, quarter turns)` per piece.
2. Take the mutual best matches. For each, count the 2×2 squares it completes with three other mutual best matches. True joints nearly always complete one; a false joint would need three more coincidences.
3. Join them in order: most squares first, then most confident.
4. Each joint fixes where one cluster sits relative to the other, including rotation. Merge them if all of these hold:
   - no two pieces land on the same cell
   - the result fits in the grid, either way round
   - every new pair of neighbours is a stud against a socket
   - flat edges lie only on the outside, and only flat edges do
   - no new pair of neighbours has a very poor score (over 3 times the typical one)
5. Otherwise record the clash. Repair uses it later.

This is Kruskal's spanning tree algorithm with geometric checks added.

**6b. Fill the gaps**

1. For every gap beside the largest cluster, score the candidate pieces against all of the gap's neighbours together.
2. Fill the gap with the clearest winner, preferring gaps with at least two neighbours. If the winner already belongs to a cluster, the whole cluster moves with it.
3. Repeat. If nothing fits, break up the smallest cluster that was in the way and carry on.

**6c. Beam search**

Fill the grid row by row, along its short side, keeping the 200 cheapest partial grids at each step. Two partial grids that used the same pieces and show the same open edges have the same future, so only the cheaper one is kept (dynamic programming). A quick pass uses only the joints already scored. If that falls short, a thorough pass scores others as needed.

**6d. Repair**

1. Each clash means one of the accepted joints linking two pieces is wrong. Trace those joints through the graph and count how many clashes each could explain.
2. Try banning each of the 8 most suspect joints, and keep the ban that clears the most clashes. Repeat until none helps.
3. Redo 6a and 6b. If pieces are still left over, lift bans or add new ones, one at a time, keeping only changes that help. Stop after 20 failures in a row (fewer on large puzzles).

The original plan had repair before the beam search. They were swapped because the quick beam pass takes well under a second and often finishes the job.

**When it stops:** all pieces are placed and every rule holds, or repair runs out of tries. In the second case the solver reports the best partial result, lists the unplaced pieces and exits with an error code. It does not claim success.

### Stage 7: Output and score

- `out/solution.csv`: piece, row, column, quarter turns, and the exact turn in degrees.
- `out/solution.png`: all the pieces drawn in place, with loose joints in red (over twice the typical gap).
- `out/pieces.png`: the corners and edges found on every piece.
- `out/report.json`: settings, timings and checks.

A separate script compares the result with the key. Original photo number `n` belongs at:

- row = `n % 9`, counted from the top
- column = `11 - n // 9`, counted from the left

This layout was inferred from the photo order. The evidence for it is strong: all 195 neighbouring pairs it predicts are a stud against a socket, and all 193 mutual best matches agree with it.

A blank puzzle looks equally valid upside down, so the score accepts the solution or its 180° rotation. It reports the share of pieces in the right cell and rotation, and the share of correct joints.

## 4. Code layout

```
solver/
  settings.py   every tunable number
  cores.py      shares work out over the CPU cores
  load.py       read the photos in batches
  shapes.py     stages 1 to 4, compiled
  kernels.py    compiled inner loops for stage 5
  match.py      stage 5
  board.py      clusters on a grid and the rules for joining them
  assemble.py   stage 6, and the grid size
  render.py     pictures
  png.py        writes PNG files on all CPU cores
  __main__.py   runs everything
score.py        compares an answer with key.csv
tests/          includes a generator for made-up puzzles of any size
out/            generated files
```

Only `score.py` and the tests read `key.csv`.

## 5. Options

| Option | Use |
|---|---|
| `python -m solver FOLDER` | solve a different set of photos |
| `--size ROWS COLS` | give the grid size, if the counts cannot settle it |
| `--threshold N` | change the grey level that separates piece from background |
| `--search full` or `fast` | force scoring every candidate, or the DTW search |

## 6. Known limits

| Limit | Detail |
|---|---|
| First run | The compiled code is built on the first run, and again after it is edited. That adds about 15 seconds once. |
| Outline noise | See the noise results below. Failures start at about 2.5 times the current joint gap. |
| Real photos at random angles | Untested. The turns were added in software, so the side wall still shows on the same sides of each piece. Re-photographing about 10 pieces at random angles would test it. |
| Large puzzles | Tested only on made-up puzzles, whose studs may be easier or harder to tell apart than real ones. |
| Slow cases | If a large, noisy puzzle needs the thorough beam pass or repair, it can take minutes. |
| Pixel distances | The settings assume pieces about 290 px across. Photos at another scale need resizing or new settings. |
| Lint | Lint touching a piece becomes part of its outline. There is some on the stud of piece 054, which is why its joint with 042 is drawn in red. The joint is correct. |

## 7. Results

**The real puzzle:** 108 of 108 pieces in the right cell and rotation, and 195 of 195 joints correct. The typical joint gap is 0.86 px and the worst is 1.84 px.

| Check on the real pieces | Result |
|---|---|
| 20 different sets of random quarter turns | all solved |
| Photos turned to random angles, 2 sets | both solved |
| Threshold at 40 and at 60 | both solved |
| One piece removed | solved, with one hole |

**Added outline noise on the real pieces,** 3 runs each:

| Typical joint gap | Runs solved |
|---|---|
| 0.86 px (no added noise) | solved |
| 1.1 px | 3 of 3 |
| 1.5 px | 3 of 3 |
| 1.8 px | 3 of 3 |
| 2.1 px | 1 of 3 (the others got 187 and 191 of 195 joints) |

**Made-up puzzles:**

| Puzzle | Typical gap | Result |
|---|---|---|
| 500 pieces | 1.3 px | solved |
| 500 pieces, 10 false joints planted | 1.3 px | solved |
| 500 pieces | 1.6 px | solved by the beam search |
| 500 pieces | 1.9 px | not solved, 414 placed |
| 1,200 pieces | 0.55 px | solved |
| 2,000 pieces | 1.0 px | solved, with 8 s of matching and 0.1 s of assembly |

The noise table and the table above were measured on `main`.

Gap filling, the beam search and repair are each tested alone, with the other steps switched off, because the real puzzle does not need them. In the repair tests, 6 or 8 false joints are planted, and repair bans nothing but those. The compiled outline code is checked against OpenCV, scikit-image and NumPy.

## 8. Speed against `main`

Measured on this computer: Ryzen 5 3600 (6 cores, 12 threads). Both versions got the same photos, one run at a time, with nothing else running. Times run from starting the command to its end. They are medians of 1 to 5 runs.

| Puzzle | Typical gap | `main` | This branch | Speed-up |
|---|---|---|---|---|
| **This puzzle, 108 pieces** | 0.86 px | 4.2 s | 2.4 s | **1.7×** |
| Made-up, 500 pieces | 1.1 px | 13.8 s | 5.2 s | **2.7×** |
| Made-up, 1,200 pieces | 1.1 px | 31.4 s | 10.5 s | **3.0×** |
| Made-up, 2,000 pieces | 0.9 px | 54.2 s | 17.8 s | **3.0×** |
| Made-up, 500 pieces, needs the beam search | 1.8 px | 168 s, only 398 placed | 9.0 s, solved | |
| Made-up, 2,000 pieces, needs the beam search | 1.1 px | stopped after 300 s | 32.3 s, solved | |

Every piece was placed correctly in all of this branch's runs. In the last two rows, most of the gain comes from turning the beam search.

What is left for 2,000 pieces: 8.1 s of matching, 5.6 s for the photos, most of it decoding PNG files, and 2.5 s for the pictures. All of these already use every core.
