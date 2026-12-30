# Puzzle solver plan

Solve a 108-piece, all-white jigsaw from photos, using only the shape of the pieces.

**Status:** built and working. It runs on an NVIDIA graphics card if there is a usable one, and otherwise on the CPU. Both place all 108 pieces correctly, with every rotation recovered: in 1.6 seconds on the graphics card, and in 2.2 seconds on the CPU. See [Results](#7-results) and [Speed](#8-speed).

This version merges a GPU solver and a faster CPU solver. The first CPU version, which took 4.2 seconds, is commit `0fe1253`.

```
uv run python -m solver     # solve src/real/, write the answer to out/
uv run python score.py      # compare the answer with key.csv
uv run python -m web        # the same in the browser: load photos, crop, set the threshold, watch it solve
uv run pytest               # run the tests, on both devices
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

### Graphics card or CPU

The solver looks for a usable card when it starts. If there is none, it says why and uses the CPU. If the card fails halfway, it starts again on the CPU. `--device gpu` or `--device cpu` forces one of them.

Both follow the same steps with the same formulas, so they give the same answers up to rounding. They differ in how they get through the heavy steps:

| Step | On the graphics card | On the CPU |
|---|---|---|
| Outlines, corners, edges | 32 photos at a time | one photo on each core |
| DTW search (large puzzles) | all pairs together | 32 sockets at a time on each core |
| Closest-point scores | 400,000 pairs at a time | one pair on each core, 8 points at a time |
| Beam search | keeps 4,000 partial grids, then 64,000 if needed | keeps 1,000, then 8,000 if needed |
| Scores for the beam search and repair | every possible joint, scored beforehand | only the joints they ask for |
| Pictures | drawn on the card while the photos are there | one piece on each core |

The rest is the same code for both, and runs on the CPU: reading photos in the background, growing, filling, repair, and writing the PNG files on all cores.

## 2. The data

- `src/real/000.png` to `src/real/107.png`: 528×528 crops, one white piece each on a dark background, in scrambled order.
- Each image was also given a random quarter turn (0, 90, 180 or 270 degrees, 27 images each). Quarter turns move pixels without changing them, so nothing was lost.
- `key.csv`: maps each scrambled number to its original photo order and records its quarter turn. Used for scoring only.
- `src/raw/`: the original photos. The solver must not read these, because their timestamps give away the order.
- `src/synth1000/` and `src/synth2000/`: made-up puzzles of 1,000 pieces (25×40) and 2,000 pieces (40×50), each with the answer in `truth.json`. They take about 300 MB and 600 MB, so they are not in git. These commands make the same ones again:

  ```
  uv run python generate.py 1000 --seed 2
  uv run python generate.py 2000
  ```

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
   - The CPU follows the line from one pixel cell to the next.
   - The graphics card finds the short segments in all cells at once. To link them into loops, each segment repeatedly replaces "my next segment" with "my next segment's next". Each round doubles the reach, so 2,000 segments take 11 rounds.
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
- **Large puzzles** first use DTW to find the 32 nearest candidates for each edge, and only score those. DTW is the dynamic programming step. For 500 pieces it compares 277,000 pairs, which takes under a millisecond on the graphics card and about 0.05 s on the CPU. The first version skipped most of these runs with lower bounds and early stopping, but running them all side by side is quicker.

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

The search may use every joint whose two lengths differ by less than 20 px, not only the ones that matching picked. Otherwise a true joint that matching left out can lead to a complete but wrong grid. That happened with one noisy copy of the real puzzle.

- The graphics card scores all those joints beforehand.
- On the CPU, that would take longer than the search itself. So a joint is only scored once a partial grid needs it, and only if that grid could still be among the cheapest. That leaves out more than half of the joints for 500 pieces, and about 85% for 2,000.

The first pass keeps 4,000 partial grids on the graphics card and 1,000 on the CPU. If it falls short, a second pass keeps 64,000 or 8,000. On seven rough 500-piece puzzles, the CPU's first pass solved three and its second pass the other four.

**6d. Repair**

Repair assembles the puzzle again and again, each time without some of the joints it doubts. One such attempt is 6a and 6b, as compiled code. It takes 0.5 to 3 ms for 108 pieces, and each CPU core works on an attempt of its own. This is the same with a graphics card, because an attempt is all decisions and look-ups, one after the other.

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
  __main__.py   runs everything
  settings.py   every tunable number
  device.py     chooses the graphics card or the CPU
  load.py       read the photos in batches
  shapes.py     what is known about each piece (stages 1 to 4)
  match.py      which joints to score, and the graph of the good ones (stage 5)
  board.py      clusters on a grid and the rules for joining them
  assemble.py   stage 6, and the grid size
  repair.py     stage 6d, compiled
  render.py     layout and labels of the pictures (stage 7)
  png.py        writes PNG files on all CPU cores
  gpu/          the heavy work on the graphics card
    outlines.py, matching.py, beam.py, pictures.py
    kernels.py    compiles and launches the GPU code
    cuda/         the GPU code: common.cu, and one file per stage
  cpu/          the heavy work on the CPU, compiled with Numba
    outlines.py, matching.py, beam.py, pictures.py
    cores.py      shares work out over the CPU cores
web/            the page in the browser, see section 9
  __main__.py   starts the server
  server.py     answers the page's requests
  photos.py     the uploaded photos, and cropping
  workbench.py  runs the solver for the page
  replay.py     turns the solver's steps into moves of pieces
  static/       the page itself: plain HTML, CSS and JavaScript
score.py        compares an answer with key.csv
generate.py     writes photos of a made-up puzzle to src/synth<pieces>/
tests/          synthetic.py cuts the made-up puzzles
out/            generated files
```

`gpu/` and `cpu/` offer the same functions, so the shared code does not need to know which one it is using.

Only `score.py` and the tests read `key.csv`.

## 5. Options

| Option | Use |
|---|---|
| `python -m solver FOLDER` | solve a different set of photos |
| `--device gpu` or `cpu` | force one device. With `gpu`, the solver stops if the card cannot be used. |
| `--size ROWS COLS` | give the grid size, if the counts cannot settle it |
| `--threshold N` | change the grey level that separates piece from background |
| `--search full` or `fast` | force scoring every candidate, or the DTW search |

## 6. Known limits

| Limit | Detail |
|---|---|
| Graphics card | Only NVIDIA cards are used, and they need the CUDA 12 toolkit (12.8 is installed here). With several cards, only the first is used. Photos over 4,096 px across are always handled on the CPU. |
| Computers without a card | CuPy, the library for the card, is installed on every Windows and Linux computer. It takes about 250 MB and is not used without a card. |
| First run | Code is compiled when it is first needed, which happens once per computer. That adds about 3 seconds for the graphics card and 12 for the CPU. The first puzzle that needs repair adds about 13 seconds, and the first beam search on the CPU about 5. |
| After changing the code | The compiled beam search and repair contain code from `cpu/matching.py`. After a change to that file, delete the `__pycache__` folders, or the old code stays in use. |
| Memory | 2,000 pieces need about 1.4 GB of graphics memory, and about 2.2 GB if the widest beam search runs. On the CPU, they need about 1.2 GB of main memory. |
| Outline noise | See the noise results below. Failures start at about 2.5 times the current joint gap. |
| "Solved" is not proof | It means every piece found a legal place. On a noisy puzzle, two similar pieces could still be swapped. Loose joints are drawn in red. |
| Real photos at random angles | Untested. The turns were added in software, so the side wall still shows on the same sides of each piece. Re-photographing about 10 pieces at random angles would test it. |
| Large puzzles | Tested only on made-up puzzles, whose studs may be easier or harder to tell apart than real ones. |
| Slow cases | A piece that fits nowhere makes every step run. A 1,200-piece puzzle with one such piece took 7 s on the graphics card and 30 s on the CPU. Both placed the other 1,199 pieces. On very noisy puzzles that cannot be solved, repair takes about 2 s for 108 pieces and 7 to 10 s for 500. |
| Pixel distances | The settings assume pieces about 290 px across. Photos at another scale need resizing or new settings. |
| Lint | Lint touching a piece becomes part of its outline. There is some on the stud of piece 054, which is why its joint with 042 is drawn in red. The joint is correct. |

## 7. Results

The graphics card and the CPU solved the same puzzles in every check below.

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
| 1.8 px | 3 of 3 (the first version: 2 of 3, see 6c) |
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

Gap filling, the beam search and repair are each tested alone, with the other steps switched off, because the real puzzle does not need them. The compiled code for both devices is also checked against plain implementations, and the two devices against each other.

## 8. Speed

Measured on this computer: Ryzen 5 3600 (6 cores, 12 threads) and RTX 4060. All versions got the same photos, one run at a time, with nothing else running. Times run from starting the command to its end, so they include starting Python, reading the photos and writing all the output files. They are medians of 2 to 5 runs, and of 1 to 5 for the first version.

| Puzzle | First version | CPU | Graphics card |
|---|---|---|---|
| **This puzzle, 108 pieces** | 4.2 s | 2.2 s (1.9×) | **1.6 s (2.7×)** |
| Made-up, 500 pieces | 13.8 s | 3.8 s (3.6×) | **2.2 s (6.2×)** |
| Made-up, 1,200 pieces | 31.4 s | 7.1 s (4.4×) | **3.3 s (9.6×)** |
| Made-up, 2,000 pieces | 54.2 s | 11.2 s (4.9×) | **4.6 s (12×)** |
| 500 pieces, needs the beam search | 168 s, only 398 placed | 6.8 s | **2.3 s** |
| 2,000 pieces, needs the beam search | stopped after 300 s | 24.9 s | **6.4 s** |

Every piece was placed correctly in all of these runs, except in the last two rows for the first version. Those two rows are mostly not about speed. The first version runs the beam search along the long side of the grid, which was a poor choice, because it leaves more open edges to keep track of.

### Where the time goes

For the 2,000-piece puzzle that needs no beam search:

| Step | First version | CPU | Graphics card |
|---|---|---|---|
| Photos to edges, with reading the files | 23.2 s | 5.6 s | 2.0 s |
| Matching | 8.8 s | 1.8 s | 0.1 s |
| Assembly | 0.3 s | 0.1 s | 0.1 s |
| Pictures, with writing the files | 20.4 s | 2.2 s | 1.0 s |
| Start-up and exit | 1.5 s | 1.3 s | 1.4 s |

Against the first version, the CPU gains from two things. The photo and picture steps now use every core. And the scoring loops are written so that each core works on 8 numbers at a time, which makes one score 6 times quicker.

### Puzzles that need repair

Repair used to run in plain Python. It is now compiled and runs on all CPU cores. For the first row the beam search was switched off, because it usually solves these puzzles first.

| Puzzle | Before | Now |
|---|---|---|
| 10 made-up puzzles, 108 pieces, very rough outlines | 4 solved, 0.2 to 14.5 s each | 9 solved, 0.04 to 2.1 s each |
| 1,200 pieces, one that fits nowhere | 5.7 s | 1.4 s |
| Real pieces with the most noise (2.4 px), 3 runs | 23 to 26 s, 49 to 93% of joints right | 1.1 to 3.8 s, 51 to 98% of joints right |

On 74 other puzzles that growing and filling could not finish, repair alone solved 70.

### What limits it now

- **This puzzle:** 1.3 of the 1.6 seconds are start-up, so a faster graphics card would not help.
- **Large puzzles on the graphics card:** it mostly waits for the CPU to decode the photos.
- **Large puzzles on the CPU:** decoding and tracing the photos takes half of the time, and it already uses every core. If the beam search is needed, scoring joints takes the most.

## 9. In the browser

`uv run python -m web` starts a small server and opens the page. Everything stays on this computer: the server only answers to its own page, and the page loads nothing from the internet. Neither needs anything installed beyond what the solver uses.

| Step | What it does |
|---|---|
| Photos | Takes PNG, JPEG, WebP, BMP or TIFF files, one by one, as a folder, or dropped on the page. The same file is only taken once. New photos replace the ones already loaded. |
| Crop | Finds the piece in each photo: the largest light thing that does not touch the edge. If the pieces fill only a small part of the photos, it cuts them all to the same size. A frame can be dragged if it is in the wrong place. |
| Threshold | Shows every outline as the slider moves, and says what is wrong with photos that cannot be read. "Find the best value" tries about 18 values and takes the one with the most mutual best matches (see stage 5), which needs no answer key. |
| Solve | Runs the solver, then plays back how it got there. The result can be saved as a picture or a list. |

**The replay.** The solver takes a fraction of a second for 108 pieces, so the page shows a recording. While it works, the solver tells the server about every join, and the server turns those into moves.

- A cluster only knows how its own pieces lie, not where it belongs in the puzzle. The page shows it where most of its pieces end up, so clusters grow like islands and meet in the right place.
- For the beam search, it shows how the winning grid was filled, not the thousands of others. For repair, it shows each attempt that was better than those before.

**"Solved" can still be wrong** if the threshold is far off. At 140, the real puzzle comes out complete, but with only 50 of 108 pieces in the right place. So the page warns if fewer than 40% of the joints match. At 110 it also warns, although that answer is right.

| Options | Use |
|---|---|
| `--port N` | listen on this port, instead of the first free one from 8000 |
| `--device gpu` or `cpu` | as for the solver |
| `--no-browser` | only print the address |

**Speed** in Chrome, on the graphics card: the 108 original photos (1920×1080) load in 1.7 s, and a new threshold shows within 0.1 s. The 2,000 pieces in `src/synth2000/` load in 7 s. The first outlines take 5 s, a new threshold after that 1 s, and "Find the best value" 14 s. The replay usually runs at 60 pictures a second.

**Limits**

- The server holds one puzzle at a time, and forgets it when it stops.
- It keeps up to 2 GB of decoded photos in memory. Beyond that, it reads them again for every new threshold.
- Photos from an iPhone in HEIC format cannot be read.
- The pieces must be lighter than the background.
- `tests/test_web.py` tests the server. The page itself was checked by hand, in Chrome.
