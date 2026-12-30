"""The server behind the page. The page itself has no tests here."""

import csv
import http.client
import io
import json
import threading
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import pytest
from puzzles import make_puzzle
from synthetic import cut, photograph

import score
from solver.assemble import solve
from solver.device import NoGPU, start
from solver.match import MatchGraph
from solver.settings import Settings
from solver.shapes import FLAT, join
from web.photos import Photos, find_piece, labels, sort_key
from web.replay import Recorder, Stopped, replay
from web.server import Server
from web.workbench import Workbench

ROOT = Path(__file__).parent.parent
ROWS, COLS = 3, 4
BLACK = 20  # grey of the background in made-up photos


class Page:
    """Asks the server what the page would ask."""

    def __init__(self, server):
        self.server, self.bench = server, server.bench

    def ask(self, method, path, body=None, headers=None):
        line = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=120)
        line.request(method, path, json.dumps(body) if isinstance(body, dict) else body, headers or {})
        answer = line.getresponse()
        data = answer.read()
        line.close()
        return answer.status, json.loads(data) if answer.headers["Content-Type"] == "application/json" else data

    def good(self, *args):
        status, data = self.ask(*args)
        assert status == 200, data
        return data

    def upload(self, photos):
        for name, image in photos.items():
            assert self.good("POST", f"/api/photos?name={quote(name)}.png", png(image)) == {"added": True}
        return self.good("GET", "/api/state")

    def solve(self, **wish):
        lines = [json.loads(line) for line in self.good("POST", "/api/solve", {"threshold": 45} | wish).splitlines()]
        return [line["stage"] for line in lines if "details" in line], lines[-1]


def png(image):
    return cv2.imencode(".png", image)[1].tobytes()


@pytest.fixture
def page(engine):
    bench = Workbench(engine.NAME)
    server = Server(0, bench)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Page(server)
    server.shutdown()
    server.server_close()
    bench.close()


@pytest.fixture(scope="module")
def puzzle():
    """({name: wide photo with a caption beside the piece, as from a phone app}, {name: cell})."""
    outlines, cells = cut(ROWS, COLS, seed=1)
    rng, photos = np.random.default_rng(0), {}
    for i, outline in enumerate(outlines):
        photo = np.full((900, 1600, 3), BLACK, np.uint8)
        x, y = rng.integers(600, 1020), rng.integers(0, 320)
        photo[y : y + 576, x : x + 576] = photograph(outline, 576, i)
        cv2.putText(photo, "made with an app", (60, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
        photos[f"piece {i}"] = photo
    return photos, {name: tuple(cell) for name, cell in zip(photos, cells)}


def right_cells(table, cells, rows=ROWS, cols=COLS):
    """How many pieces of a solution.csv are where they belong, whichever way up."""
    got = {row["piece"]: (int(row["row"]), int(row["col"])) for row in csv.DictReader(io.StringIO(table.decode("utf-8-sig")))}
    turned = {p: (rows - 1 - r, cols - 1 - c) for p, (r, c) in got.items()}
    return max(sum(spots.get(p) == cell for p, cell in cells.items()) for spots in (got, turned))


# ------------------------------------------------------------------ all of it


def test_from_photos_to_solution(page, puzzle):
    photos, cells = puzzle
    state = page.upload(photos)
    assert [photo["name"] for photo in state["photos"]] == [f"piece {i}" for i in range(ROWS * COLS)]
    assert [photo["label"] for photo in state["photos"]] == [str(i) for i in range(ROWS * COLS)]
    crop = state["crop"]
    assert crop["on"] and crop["automatic"] and not crop["doubtful"] and 400 < crop["size"] < 576
    assert all(photo["frame"][2:] == [crop["size"]] * 2 for photo in state["photos"])

    found = page.good("POST", "/api/outlines", {"threshold": 45})
    assert found["readable"] == found["kinds"]["flat"] - 2 == ROWS * COLS and not found["unreadable"]
    assert found["matching"] == found["possible"] == ROWS * (COLS - 1) + COLS * (ROWS - 1)
    assert found["device"].lower().startswith(page.bench.wanted)
    assert page.good("POST", "/api/outlines", {"threshold": 45, "detail": False}).get("pieces") is None

    stages, last = page.solve()
    assert stages[:4] == ["outlines", "matching", "grid", "grow"]
    answer = last["answer"]
    assert answer["complete"] and (answer["rows"], answer["cols"], answer["placed"]) == (ROWS, COLS, ROWS * COLS)
    assert right_cells(page.good("GET", "/api/solution/csv"), cells) == ROWS * COLS
    picture = cv2.imdecode(np.frombuffer(page.good("GET", "/api/solution/png"), np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape[1] == pytest.approx(0.4 * answer["wide"] + 80, abs=2)


def test_the_real_puzzle_needs_no_cropping(page):
    state = page.upload({path.stem: cv2.imread(str(path)) for path in sorted((ROOT / "src" / "real").glob("*.png"))})
    assert not state["crop"]["on"] and len(state["photos"]) == 108
    assert page.solve()[1]["answer"]["complete"]
    rows = csv.DictReader(io.StringIO(page.good("GET", "/api/solution/csv").decode("utf-8-sig")))
    found = {row["piece"]: (int(row["row"]), int(row["col"]), int(row["quarter_turns_cw"])) for row in rows}
    assert score.compare(found, score.truth(score.read(ROOT / "key.csv"))) == (108, 108, 195, 195)


def test_bad_photos_are_named_and_left_out(page, puzzle):
    photos, cells = puzzle
    blank = np.full((900, 1600, 3), BLACK, np.uint8)
    state = page.upload(photos | {"piece 5": blank, "piece 99": blank + 1})
    ids = {photo["name"]: photo["id"] for photo in state["photos"]}
    assert set(state["crop"]["doubtful"]) == {ids["piece 5"], ids["piece 99"]}
    found = page.good("POST", "/api/outlines", {"threshold": 45})
    assert found["unreadable"] == {ids["piece 5"]: "no outline found", ids["piece 99"]: "no outline found"}
    assert set(found["pieces"]) == set(ids.values()) - set(found["unreadable"])

    answer = page.solve()[1]["answer"]
    assert answer["complete"] and answer["missing"] == 1 and len(answer["unreadable"]) == 2
    assert right_cells(page.good("GET", "/api/solution/csv"), cells) == ROWS * COLS - 1
    assert page.solve(threshold=250)[1] == {"error": "none of the photos shows a piece that can be read at this threshold"}


def test_every_threshold_gets_an_answer(page, puzzle):
    page.upload(dict(list(puzzle[0].items())[:3]))
    for level in (1, 19, 20, 21, 45, 204, 206, 254):
        found = page.good("POST", "/api/outlines", {"threshold": level})
        assert found["readable"] + len(found["unreadable"]) == 3
    assert page.ask("POST", "/api/outlines", {"threshold": 255})[0] == 400


# ------------------------------------------------------------------- cropping


def white(shape, *boxes):
    photo = np.full((*shape, 3), BLACK, np.uint8)
    for x, y, wide, tall in boxes:
        photo[y : y + tall, x : x + wide] = 200
    return photo


def test_the_piece_is_the_largest_thing_inside_the_photo():
    photo = white((1000, 2000), (900, 300, 300, 400), (100, 100, 60, 60), (0, 0, 2000, 250))
    x, y, wide, tall = find_piece(photo)
    assert np.allclose((x, y, wide, tall), (900, 300, 300, 400), atol=6)
    assert find_piece(white((500, 500))) is None
    grain = np.random.default_rng(0).integers(10, 30, (500, 500, 3), np.uint8)
    assert find_piece(grain) is None


@pytest.fixture
def store():
    photos = Photos()
    yield photos
    photos.close()


def test_the_crop_stays_inside_the_photo_and_can_be_moved(store):
    middle = store.add("a", png(white((1000, 2000), (900, 300, 300, 400))))
    corner = store.add("b", png(white((1000, 2000), (10, 590, 300, 400))))
    crop = store.crop
    assert crop.on and crop.size == pytest.approx(400 * (1 + 2 * store.room), abs=16)
    assert crop.frames[corner.id][:2] == (0, 1000 - crop.size)
    assert store.piece(middle.id).shape == (crop.size, crop.size, 3)
    # the piece is in the middle of its picture
    assert np.allclose(np.argwhere(store.piece(middle.id)[..., 0] > 100).mean(0), crop.size / 2, atol=4)

    untouched = store.piece(corner.id)
    store.move(middle.id, (500, 500))
    assert store.crop.version != crop.version and store.piece(middle.id).max() == BLACK
    assert store.piece(corner.id) is untouched  # not read again
    store.move(middle.id, None)
    assert store.crop == crop
    store.set_crop(False, store.room)
    assert store.piece(middle.id).shape == (1000, 2000, 3)


def test_one_odd_photo_does_not_change_the_others(store):
    for i in range(5):
        store.add(str(i), png(white((1000, 2000), (900 + i, 300, 300, 400))))
    before = store.crop.size
    odd = store.add("odd", png(white((1000, 2000), (50, 50, 1500, 800))))
    assert store.crop.size == before and store.crop.doubtful == [odd.id]
    store.move(odd.id, (700, 500))
    assert store.crop.doubtful == []


def test_the_same_file_twice_and_the_same_name_twice(store):
    one, two = png(white((400, 400), (100, 100, 200, 200))), png(white((400, 400), (110, 100, 200, 200)))
    assert store.add("a", one).name == "a"
    assert store.add("b", one) is None
    assert store.add("a", two).name == "a (2)"
    with pytest.raises(ValueError, match="not a picture"):
        store.add("c", b"hello")
    store.remove()
    again = store.add("a", one)
    assert again.name == "a" and again.place == (0, len(one))  # the space is used again
    assert store.whole(again.id).shape == (400, 400, 3)


def test_names():
    assert sorted(["b 10", "b 9", "a", "B 1"], key=sort_key) == ["a", "B 1", "b 9", "b 10"]
    assert labels(["Shot 13-28-54", "Shot 13-29-11"]) == ["28-54", "29-11"]
    assert labels(["p100", "p101"]) == ["100", "101"]  # not "0" and "1"
    assert labels(["same", "same 2"]) == ["same", " 2"]
    assert labels(["one"]) == ["one"]


# --------------------------------------------------------------------- replay


def follow(frames, count):
    """Plays the frames as the page does. Returns the final {piece: place} and the clusters over time."""
    place, home, clusters = {}, {}, []
    for frame in frames:
        for p in frame.get("loose", ()):
            place.pop(p, None), home.pop(p, None)
        for p, *at in frame.get("move", ()):
            assert 0 <= p < count
            place[p], home[p] = at, frame["island"]
        clusters.append(Counter(home.values()))
    return place, clusters


@pytest.mark.parametrize("way", ["grow", "beam", "repair"])
def test_the_replay_ends_with_the_solution(engine, monkeypatch, way):
    shapes, _ = make_puzzle(engine, 9, 12, 0, {"grow": 0.4, "beam": 1.0, "repair": 2.0}[way])
    if way == "repair":
        monkeypatch.setattr("solver.assemble.beam", lambda *args: {})
    elif way == "beam":
        monkeypatch.setattr("solver.assemble.grow", lambda board: None)
        monkeypatch.setattr("solver.assemble.Filler.run", lambda self: None)
    told = []
    record = Recorder(lambda what, details: told.append(what))
    solution = solve(MatchGraph(shapes.edges, Settings(), engine), None, record)
    assert solution.method == way and solution.complete and way in told
    # places that can be told apart: 100 pixels to a cell
    final = {p: (100.0 * c, 100.0 * r, float(t)) for p, (r, c, t) in solution.spots.items()}
    frames = replay(record.events, solution, shapes, final)
    json.dumps(frames)
    place, clusters = follow(frames, len(shapes))
    assert {p: tuple(at) for p, at in place.items()} == final
    # already before the last frame, which only tidies up
    assert sum(tuple(at) == final[p] for p, at in follow(frames[:-1], len(shapes))[0].items()) == len(shapes)
    assert clusters[-2].most_common(1)[0][1] == len(shapes)
    if way == "grow":
        for frame in frames:
            if "joint" in frame:  # the two sides must end up against each other
                a, side_a, b, side_b = frame["joint"]
                (r, c, t), (r2, c2, t2) = solution.spots[a], solution.spots[b]
                assert abs(r - r2) + abs(c - c2) == 1 and (side_a + t - side_b - t2) % 4 == 2
    if way == "beam":  # row by row along the longer side, one piece at a time
        cells = [solution.spots[frame["move"][0][0]][:2] for frame in frames if len(frame.get("move", ())) == 1][-108:]
        assert len(set(cells)) == 108 and len({c for _, c in cells[:9]}) == 1


def test_a_puzzle_that_stays_unsolved_leaves_pieces_loose(engine):
    # one piece from the middle is swapped for one of another puzzle
    pair = [make_puzzle(engine, 4, 5, seed)[0] for seed in (0, 7)]
    ours, strange = (int(np.nonzero((shapes.edges.kind.reshape(-1, 4) != FLAT).all(1))[0][0]) for shapes in pair)
    mixed = join([pair[0].without(ours), pair[1].without(*set(range(20)) - {strange})])
    record = Recorder(lambda *_: None)
    solution = solve(MatchGraph(mixed.edges, Settings(), engine), None, record)
    assert solution.unplaced == [19]
    final = {p: (100.0 * c, 100.0 * r, float(t)) for p, (r, c, t) in solution.spots.items()}
    place, _ = follow(replay(record.events, solution, mixed, final), 20)
    assert set(place) == set(range(19))


# --------------------------------------------------------------------- server


def test_only_the_own_page_may_ask(page):
    own = f"127.0.0.1:{page.server.server_port}"
    assert page.ask("GET", "/api/state")[0] == 200
    assert page.ask("GET", "/api/state", None, {"Host": "evil.example"})[0] == 403
    assert page.ask("DELETE", "/api/photos", None, {"Origin": "https://evil.example"})[0] == 403
    assert page.ask("DELETE", "/api/photos", None, {"Origin": f"http://{own}"})[0] == 200


def test_pages_and_wrong_addresses(page):
    assert b"<title>Puzzle solver</title>" in page.good("GET", "/")
    for name in ("app.js", "api.js", "board.js", "shape.js", "threshold.js", "style.css", "favicon.svg"):
        assert page.good("GET", f"/{name}")
    for path in ("/../server.py", "/%2e%2e/server.py", "/..%5cserver.py", "/C:/Windows/win.ini", "/nothing.js", "/api", "/api/nothing"):
        assert page.ask("GET", path)[0] == 404, path


def test_mistakes_get_an_answer(page, puzzle):
    assert page.ask("POST", "/api/photos?name=a.png", b"hello") == (400, {"error": "this is not a picture that can be read"})
    assert page.ask("GET", "/api/photos/none/piece")[1] == {"error": "that photo is no longer there"}
    assert page.ask("GET", "/api/solution/csv")[0] == 400  # nothing solved yet
    page.upload(dict(list(puzzle[0].items())[:3]))
    assert "fit" in page.solve(size=[1, 2])[1]["error"]
    assert page.ask("POST", "/api/solve", {"threshold": 45, "size": [0, 5]})[0] == 400


def test_nobody_waiting_stops_the_solver(page, puzzle):
    page.upload(puzzle[0])

    def tell(what, details):
        if what == "grow":
            raise Stopped

    with pytest.raises(Stopped):
        page.bench.solve(45, None, tell)
    assert page.bench.answer is None
    assert page.solve()[1]["answer"]["complete"]  # and it can start again


def test_the_cpu_takes_over_if_the_gpu_gives_up(puzzle, monkeypatch):
    try:
        gpu = start("gpu", Settings())[0]
    except NoGPU as reason:
        pytest.skip(f"the GPU cannot be used: {reason}")

    def fail(*args):
        raise gpu.Trouble[-1](999)

    monkeypatch.setattr(gpu, "Scores", fail)
    bench = Workbench()
    for name, image in puzzle[0].items():
        bench.photos.add(name, png(image))
    answer = bench.solve(45, None, lambda *_: None)
    bench.close()
    assert answer["complete"] and answer["device"].startswith("CPU")
    assert "gave up" in answer["note"]
