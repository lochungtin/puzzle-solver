import json

import pytest

from generate import grid, main


@pytest.mark.parametrize(
    "numbers, want",
    [([1000], (25, 40)), ([2000], (40, 50)), ([108], (9, 12)), ([4], (2, 2)), ([12], (3, 4)), ([20, 50], (20, 50)), ([50, 20], (50, 20))],
)
def test_the_grid_follows_from_the_numbers(numbers, want):
    assert grid(numbers) == want


@pytest.mark.parametrize(
    "numbers, why",
    [
        ([997], r"Try 992 \(31 x 32\) or 999 \(27 x 37\)"),  # 997 is a prime number
        ([5], r"Try 4 \(2 x 2\) or 6 \(2 x 3\)"),
        ([3], "at least 4"),
        ([-1000], "at least 4"),
        ([1, 20], "at least 2 rows"),
        ([2, 3, 4], "Give the number of pieces"),
    ],
)
def test_numbers_that_make_no_puzzle(numbers, why):
    with pytest.raises(ValueError, match=why):
        grid(numbers)


def test_a_puzzle_is_written_and_not_overwritten(tmp_path, capsys):
    main(["3", "4"], tmp_path)
    folder = tmp_path / "synth12"
    assert sorted(path.name for path in folder.iterdir()) == [f"{i:02d}.png" for i in range(12)] + ["truth.json"]
    truth = json.loads((folder / "truth.json").read_text())
    assert (truth["rows"], truth["cols"]) == (3, 4)
    assert sorted(map(tuple, truth["cells"].values())) == [(r, c) for r in range(3) for c in range(4)]

    before = (folder / "00.png").read_bytes()
    with pytest.raises(SystemExit):
        main(["12", "--seed", "2"], tmp_path)
    assert "already there" in capsys.readouterr().err and (folder / "00.png").read_bytes() == before
    main(["12", "--seed", "2", "--replace"], tmp_path)
    assert (folder / "00.png").read_bytes() != before
