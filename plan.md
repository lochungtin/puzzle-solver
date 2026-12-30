# Puzzle solver plan

Solve a 108-piece, all-white jigsaw from photos, using only the shape of the pieces.

**Status:** built and working. This branch, `gpu`, does the heavy work on an NVIDIA graphics card. The CPU version is on `main`. Both place all 108 pieces correctly, with every rotation recovered. This version takes 1.6 seconds instead of 4.3, and the gap grows with the size of the puzzle. See [Results](#7-results) and [Speed](#8-speed-against-the-cpu-version).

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

### What is different from the CPU version

| Step | CPU version | This version |
|---|---|---|
| Outlines, corners, edges | one piece at a time, on one core | 32 photos at a time, while the next 32 are being read |
| DTW search (large puzzles) | skips work with lower bounds and early stopping | runs DTW on every candidate, because the shortcuts would cost more than they save |
| Beam search | keeps 200 partial grids | keeps 4,000, then 64,000 if needed |
| Beam direction | rows along the long side | rows along the short side, which leaves fewer open edges to keep track of |
| Scores for the beam | first tries with only the joints already scored | scores every possible joint first |
| Order of assembly | grow, fill, beam, repair | the same, but filling is skipped at first if more than 40 pieces are left |
| Growing and filling | on the CPU | unchanged, still on the CPU |
| Repair | changes one ban at a time | compiled, and tries about 200 changes side by side on all CPU cores |
| Pictures | drawn piece by piece | drawn on the GPU while the photos are there |
| Writing PNG files | one core | all cores |

The scoring formulas and settings are the same, so both versions give the same answers up to rounding.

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
   - Every pixel cell that the outline crosses gives one short segment, all found at once.
   - To link them into loops, each segment repeatedly replaces "my next segment" with "my next segment's next". Each round doubles the reach, so 2,000 segments take 11 rounds.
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
- **Large puzzles** first use DTW to find the 32 nearest candidates for each edge, and only score those. DTW is the dynamic programming step. The CPU version avoids most DTW runs with lower bounds and early stopping. The GPU runs them all: 278,000 pairs take under a millisecond.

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

Four steps, each used only if the ones before leave pieces over. This puzzle needs only the first.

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

Used when growing leaves at most 40 pieces. With more, the beam search is quicker and more reliable, so it goes first.

1. For every gap beside the largest cluster, score the candidate pieces against all of the gap's neighbours together.
2. Fill the gap with the clearest winner, preferring gaps with at least two neighbours. If the winner already belongs to a cluster, the whole cluster moves with it.
3. Repeat. If nothing fits, break up the smallest cluster that was in the way and carry on.

**6c. Beam search**

Fill the grid row by row, keeping the cheapest partial grids at each step. Two partial grids that used the same pieces and show the same open edges have the same future, so only the cheaper one is kept (dynamic programming). A hash table finds these twins.

Before it starts, every pair whose lengths differ by less than 20 px gets a score. Without this step, a true joint that matching left out can lead to a complete but wrong grid. That happened with one noisy copy of the real puzzle.

The first pass keeps 4,000 partial grids. If it falls short, a second pass keeps 64,000.

**6d. Repair**

Repair assembles the puzzle again and again, each time without some of the joints it doubts. One such attempt is 6a and 6b, as compiled code. It takes 0.5 to 3 ms for 108 pieces, and each CPU core works on an attempt of its own.

1. The first attempt bans nothing, but filling now gets to try all the leftover pieces, however many there are.
2. Each clash means one of the accepted joints linking two pieces is wrong. Trace those joints through the graph and count how many clashes each could explain. The joints that explain the most are the suspects.
3. Ban each of the 24 most suspect joints in an attempt of its own, growing only. Keep the ban that clears the most clashes. Repeat until none helps.
4. Fill the gaps. If pieces are still left over, take the 8 best attempts and change their bans: lift one, or add one of the 24 joints they suspect most. That makes about 200 new attempts. Repeat, and stop after 2 rounds without progress.

The best attempt is the one whose joints fit best in total. That is a better guide than the number of pieces placed: in all 7 unsolved puzzles checked, the true layout had the highest total.

A ban only steers how the puzzle comes together. Once no other piece fits, the last gaps are filled without the bans. A ban sometimes catches a true joint, and would then keep its piece out.

The original plan had repair before the beam search. They were swapped because the beam search is quick and often finishes the job.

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
  gpu.py        compiles and launches the GPU code
  cuda/         the GPU code
    common.cu     shared helpers
    outline.cu    stage 1
    corners.cu    stages 2 to 4
    match.cu      stage 5
    beam.cu       stage 6c
    picture.cu    stage 7
  load.py       read the photos in batches
  shapes.py     stages 1 to 4
  match.py      stage 5
  board.py      clusters on a grid and the rules for joining them
  assemble.py   stage 6, and the grid size
  repair.py     stage 6d, compiled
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
| Graphics card | Needs an NVIDIA card and the CUDA 12 toolkit (12.8 is installed here). Only one card is used, the first that CuPy lists: the RTX 4060 here. Without a card, use `main`. |
| First run | The GPU code is compiled on the first run, and again after it is edited or the driver changes. That adds about 2 seconds once. The first puzzle that needs repair also compiles that step, which adds about 12 seconds once. |
| Memory | 2,000 pieces need about 1.6 GB of graphics memory, and about 2.1 GB if the widest beam search runs. If memory runs out during the beam search, the solver carries on without it. |
| Outline noise | See the noise results below. Failures start at about 2.5 times the current joint gap. |
| "Solved" is not proof | It means every piece found a legal place. On a noisy puzzle, two similar pieces could still be swapped. Loose joints are drawn in red. |
| Real photos at random angles | Untested. The turns were added in software, so the side wall still shows on the same sides of each piece. Re-photographing about 10 pieces at random angles would test it. |
| Large puzzles | Tested only on made-up puzzles, whose studs may be easier or harder to tell apart than real ones. |
| Slow cases | A piece that fits nowhere makes every step run. A 1,200-piece puzzle with one such piece took 6.8 s and got the other 1,199 pieces placed. On very noisy puzzles that cannot be solved, repair takes about 1 s for 108 pieces and 10 s for 500. |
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

| Typical joint gap | Runs with every joint right |
|---|---|
| 0.86 px (no added noise) | solved |
| 1.1 px | 3 of 3 |
| 1.5 px | 3 of 3 |
| 1.8 px | 3 of 3 (the CPU version: 2 of 3, see 6c) |
| 2.1 px | 2 of 3 (the other got 183 of 195 joints) |
| 2.4 px | 0 of 3 |

**Made-up puzzles, from photos:**

| Puzzle | Typical gap | Result |
|---|---|---|
| 500 pieces | 1.1 px | solved by growing and filling |
| 500 pieces | 1.8 px | solved by the beam search |
| 1,200 pieces | 1.1 px | solved by growing and filling |
| 1,200 pieces, one damaged | 1.1 px | the other 1,199 placed |
| 2,000 pieces | 0.9 px | solved by growing and filling |
| 2,000 pieces | 1.1 px | solved by the beam search |

Gap filling, the beam search and repair are each tested alone, with the other steps switched off, because the real puzzle does not need them. The GPU code is also checked against plain implementations that run on the CPU.

## 8. Speed against the CPU version

Measured on this computer: Ryzen 5 3600 (6 cores, 12 threads) and RTX 4060. Both versions got the same photos, one run at a time, with nothing else running. Times run from starting the command to its end, so they include starting Python, reading the photos and writing all the output files. They are medians of 3 to 5 runs for the GPU version and 1 to 5 for the CPU version.

| Puzzle | CPU version | GPU version | Speed-up |
|---|---|---|---|
| **This puzzle, 108 pieces** | 4.3 s | 1.6 s | **2.7×** |
| Made-up, 500 pieces | 13.8 s | 2.2 s | **6.3×** |
| Made-up, 1,200 pieces | 31.4 s | 3.3 s | **9.5×** |
| Made-up, 2,000 pieces | 54.2 s | 4.6 s | **12×** |

Every piece was placed correctly in all of these runs.

Starting Python and the GPU library takes about 1.3 of the GPU version's seconds. Leaving start-up out, by solving several times in one process, this puzzle takes 0.19 s instead of 2.8 s (15×), and 500 pieces take 0.8 s instead of 12.1 s (16×).

### Where the time goes

For the 2,000-piece puzzle:

| Step | CPU version | GPU version | Speed-up |
|---|---|---|---|
| Photos to edges, with reading the files | 23.2 s | 1.95 s | 12× |
| Matching | 8.8 s | 0.07 s | 128× |
| Assembly | 0.25 s | 0.11 s | 2× |
| Pictures, with writing the files | 20.4 s | 0.96 s | 21× |
| Start-up and exit | 1.5 s | 1.4 s | 1× |

### Puzzles that need the beam search

These two are the same kind of puzzle, but growing gets stuck on them.

| Puzzle | CPU version | CPU version, beam turned | GPU version |
|---|---|---|---|
| 500 pieces, rough outlines | 168 s, only 398 placed | 18.0 s, solved | 2.3 s, solved |
| 2,000 pieces | stopped after 300 s | 68.3 s, solved | 6.0 s, solved |

Most of the gap to the first column is not due to the graphics card. The CPU version fills the grid along its long side, which was a poor choice. The middle column is a test copy with only that changed. Compared with it, the GPU version is 8 to 11 times faster. `main` still has the old direction.

The CPU figures here are single runs, and the 168 s leaves out about 1 s of start-up.

### Puzzles that need repair

Repair used to run in plain Python, as it still does in the CPU version. It is now compiled and runs on all CPU cores. For this test the beam search was switched off, because it usually solves these puzzles first.

| Puzzle | Before | Now |
|---|---|---|
| 10 made-up puzzles, 108 pieces, very rough outlines | 4 solved, 0.2 to 14.5 s each | 9 solved, 0.04 to 1.8 s each |
| 1,200 pieces, one that fits nowhere | 5.7 s | 1.3 s |
| Real pieces with the most noise (2.4 px), 3 runs | 23 to 26 s, 49 to 93% of joints right | 1.1 s, 53 to 98% of joints right |

On 74 other puzzles that growing and filling could not finish, repair alone solved 70.

### What else is not due to the graphics card

- **Outlines:** the CPU version uses one core here. Spread over 6 processes, that step took 1.8 s instead of 4.9 s for 500 pieces, not counting the time to start the processes. The GPU version takes about 0.5 s, including reading the files.
- **Writing PNG files:** this version compresses them on all cores. The CPU version could do the same.

### What limits it now

- **This puzzle:** 1.3 of the 1.6 seconds are start-up. A faster graphics card would not help.
- **Large puzzles:** the GPU mostly waits for the CPU to decode the photos. For 2,000 pieces, decoding alone takes 1.6 s.
