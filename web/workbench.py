"""What the page can ask for: outlines at some threshold, and the solved puzzle."""

import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np

from solver.assemble import Solution, solve
from solver.device import NoGPU, brief, start
from solver.load import BATCH
from solver.match import MatchGraph
from solver.render import listing, solution_picture, straighten
from solver.settings import Settings
from solver.shapes import KIND_NAMES, SOCKET, STUD, Shapes, Unreadable, join, read_shapes

from .photos import Photos, labels
from .replay import Recorder, replay

FINE = 4  # outlines are sent as whole numbers of a quarter of a pixel


@dataclass
class Answer:
    solution: Solution
    shapes: Shapes  # named by photo id
    settings: Settings
    typical: float
    version: str  # of the crop


class Workbench:
    def __init__(self, device="auto"):
        self.photos = Photos()
        self.wanted = device
        self.engine = None
        self.note = None  # why the GPU is not used
        self.answer = None
        # The engine does one thing at a time. The other threads read photos.
        self.desk = ThreadPoolExecutor(1)
        self.readers = ThreadPoolExecutor()

    def close(self):
        self.desk.shutdown(cancel_futures=True)
        self.readers.shutdown(cancel_futures=True)
        self.photos.close()

    # ---------------------------------------------------------------- engine

    def start(self):
        """(engine, description). NoGPU if the GPU is insisted on but cannot be used."""
        if self.engine is None:
            try:
                self.engine = start("cpu" if self.wanted == "cpu" else "gpu", Settings())
            except NoGPU as reason:
                if self.wanted == "gpu":
                    raise
                self.note = f"The GPU cannot be used: {reason}"
                self.engine = start("cpu", Settings())
        return self.engine

    def device(self):
        return self.desk.submit(self.start).result()[1]

    def work(self, job):
        """job(engine, description, note), or the same on the CPU if the GPU gives up."""

        def run():
            engine, device = self.start()
            try:
                return job(engine, device, self.note)
            except engine.Trouble as error:
                if self.wanted == "gpu":
                    raise
                return job(*start("cpu", Settings()), f"The GPU gave up, so this ran on the CPU. {brief(error)}")

        return self.desk.submit(run).result()

    # -------------------------------------------------------------- outlines

    def brightness(self):
        """How many pixels of what the solver sees have each grey level from 0 to 255."""

        def count(key):
            gray = cv2.cvtColor(self.photos.piece(key), cv2.COLOR_BGR2GRAY)
            return cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()

        total = sum(self.readers.map(count, [photo.id for photo in self.photos.sorted()]), np.zeros(256))
        return total.astype(int).tolist()

    def batches(self, ids):
        for at in range(0, len(ids), BATCH):
            names = ids[at : at + BATCH]
            yield names, list(self.readers.map(self.photos.piece, names))

    def read(self, engine, settings):
        """(shapes named by photo id, {id: what is wrong}). Shapes are None if no photo is any good."""
        parts, problems = [], {}
        for names, images in self.batches([photo.id for photo in self.photos.sorted()]):
            while names:
                try:
                    parts.append(read_shapes([(names, images)], settings, engine))
                    break
                except Unreadable as error:  # leave those out, and try the others again
                    problems |= error.problems
                    good = [i for i, name in enumerate(names) if name not in error.problems]
                    names, images = [names[i] for i in good], [images[i] for i in good]
        return join(parts) if parts else None, problems

    def outlines(self, threshold, detail=True):
        """What the solver makes of the photos when they are cut at this grey level."""
        settings = replace(Settings(), threshold=float(threshold))

        def job(engine, device, note):
            began = time.perf_counter()
            crop = self.photos.crop
            shapes, problems = self.read(engine, settings)
            found = {"threshold": threshold, "version": crop.version, "unreadable": problems, "device": device, "note": note}
            found |= {"readable": len(shapes) if shapes else 0, "matching": 0, "possible": 0, "typical": None}
            if shapes:
                count = np.bincount(shapes.edges.kind, minlength=3).tolist()
                found["kinds"] = dict(zip(KIND_NAMES, count))
                found["possible"] = min(count[STUD], count[SOCKET])
                if found["possible"] and len(shapes) > 1:
                    graph = MatchGraph(shapes.edges, settings, engine)
                    found["matching"] = len(graph.mutual_best()[0])
                    found["typical"] = round(graph.typical, 3)
                if detail:
                    found["pieces"] = dict(zip(shapes.names, describe(shapes)))
            found["seconds"] = round(time.perf_counter() - began, 3)
            return found

        return self.work(job)

    # --------------------------------------------------------------- solving

    def solve(self, threshold, size, tell):
        """The solved puzzle, and how it came about. New stages are told at once: tell(what, details)."""
        settings = replace(Settings(), threshold=float(threshold))

        def job(engine, device, note):
            times, last = {}, time.perf_counter()

            def lap(stage):
                nonlocal last
                now = time.perf_counter()
                times[stage], last = round(now - last, 3), now

            self.answer = None
            tell("outlines", len(self.photos.all))
            version = self.photos.crop.version
            shapes, problems = self.read(engine, settings)
            if not shapes:
                raise ValueError("none of the photos shows a piece that can be read at this threshold")
            lap("outlines")
            tell("matching", len(shapes))
            graph = MatchGraph(shapes.edges, settings, engine)
            lap("matching")
            record = Recorder(tell)
            solution = solve(graph, size, record)
            lap("assembly")
            piece, _, pose, box = straighten(solution, shapes, engine.Gallery(settings))
            self.answer = Answer(solution, shapes, settings, graph.typical, version)

            x, y = shapes.middle[piece].T
            cos, sin, right, down = pose.T
            place = np.c_[cos * x - sin * y + right, sin * x + cos * y + down].round(1).tolist()
            turn = np.degrees(np.arctan2(sin, cos)).round(2).tolist()
            final = {p: (*at, angle) for p, at, angle in zip(piece.tolist(), place, turn)}
            turned = {name: degrees for name, *_, degrees in listing(solution, shapes)[1:]}
            cost = np.array([cost for *_, cost in solution.joints] or [0.0])
            return {
                "rows": solution.rows, "cols": solution.cols, "missing": solution.missing,
                "complete": solution.complete, "method": solution.method, "log": solution.log,
                "placed": len(solution.spots), "count": len(shapes), "unreadable": problems,
                "matching": solution.log["mutual_matches"], "possible": min(len(graph.studs), len(graph.sockets)),
                "joints": len(solution.joints), "typical": round(float(np.median(cost)), 2),
                "worst": round(float(cost.max()), 2), "refused_above": round(2 * graph.typical, 2),
                "loose": [[a // 4, a % 4, b // 4, b % 4, round(c, 2)] for a, b, c in solution.joints if c > 2 * graph.typical],
                "seconds": times, "device": device, "note": note, "version": version,
                "wide": round(float(box[:, 2].max()), 1), "tall": round(float(box[:, 3].max()), 1),
                "pieces": [
                    {"id": name, "spot": solution.spots.get(p), "degrees": turned.get(name), **about}
                    for p, (name, about) in enumerate(zip(shapes.names, describe(shapes)))
                ],
                "frames": replay(record.events, solution, shapes, final),
            }  # fmt: skip

        return self.work(job)

    def _named(self):
        """(the last answer, {photo id: name})."""
        answer = self.answer
        if answer is None or answer.version != self.photos.crop.version:
            raise ValueError("the puzzle has not been solved yet, or the photos have changed since")
        return answer, {photo.id: photo.name for photo in self.photos.sorted()}

    def table(self):
        """The places of the pieces, as the text of a CSV file."""
        answer, names = self._named()
        text = io.StringIO()
        shapes = replace(answer.shapes, names=[names[key] for key in answer.shapes.names])
        csv.writer(text).writerows(listing(answer.solution, shapes))
        return text.getvalue()

    def picture(self):
        """The finished puzzle as a PNG file."""
        answer, names = self._named()
        short = dict(zip(names, labels(list(names.values()))))

        def job(engine, *_):
            gallery = engine.Gallery(answer.settings)
            read_shapes(self.batches(answer.shapes.names), answer.settings, engine, gallery)
            shapes = replace(answer.shapes, names=[short[key] for key in answer.shapes.names])
            return solution_picture(answer.solution, shapes, gallery, 2 * answer.typical)

        return cv2.imencode(".png", self.work(job), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()


def describe(shapes):
    """For each piece, its outline and which part of it is which side, small enough to send."""
    count, points = shapes.outline.shape[:2]
    step = 3 if count <= 300 else 6
    lines = (shapes.outline * FINE).round().astype(int)
    kinds = shapes.edges.kind.reshape(-1, 4).tolist()
    for line, corner, kind in zip(lines, shapes.corner, kinds):
        stay = np.unique(np.r_[np.arange(0, points, step), corner])
        yield {"line": line[stay].ravel().tolist(), "corner": np.searchsorted(stay, corner).tolist(), "kind": kind}
