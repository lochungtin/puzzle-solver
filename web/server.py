"""The web server: hands out the page, and passes its requests on to the workbench.

It only listens to this computer, and only to its own page: other sites that are open in the
browser cannot use it.
"""

import json
import queue
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import cv2

from solver.device import NoGPU, brief

from .photos import labels
from .replay import Stopped
from .workbench import Workbench

STATIC = Path(__file__).parent / "static"
TYPES = {
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
}  # fmt: skip
LARGEST = 200 * 2**20  # bytes in one uploaded photo
KNOWN = {ValueError, KeyError, NoGPU}  # expected trouble; anything else is a bug and goes to the console


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, two servers could otherwise share a port
    request_queue_size = 64

    def __init__(self, port, bench: Workbench):
        super().__init__(("127.0.0.1", port), Handler)
        self.bench = bench
        self.hosts = {f"{name}:{self.server_port}" for name in ("127.0.0.1", "localhost")}

    @property
    def address(self):
        return f"http://127.0.0.1:{self.server_port}/"

    def handle_error(self, request, client_address):
        """A browser that hangs up early is nothing to report."""
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True  # small answers would otherwise wait for 40 ms

    def log_message(self, *args):
        pass

    # --------------------------------------------------------------- answers

    def send(self, body, kind, code=200, **headers):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'")
        if self.close_connection:
            self.send_header("Connection", "close")
        for name, value in ({"Cache-Control": "no-store"} | headers).items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, code=200):
        self.send(json.dumps(data, separators=(",", ":")).encode(), "application/json", code)

    def body(self):
        size = int(self.headers.get("Content-Length") or 0)
        if size > LARGEST:
            self.close_connection = True  # do not read the rest
            raise ValueError(f"the file is larger than {LARGEST >> 20} MB")
        return self.rfile.read(size)

    def do_GET(self):
        self.answer("GET")

    def do_POST(self):
        self.answer("POST")

    def do_DELETE(self):
        self.answer("DELETE")

    def answer(self, method):
        host, origin = self.headers.get("Host"), self.headers.get("Origin")
        if host not in self.server.hosts or origin not in (None, f"http://{host}"):
            self.close_connection = True
            return self.send_json({"error": "this server only talks to its own page"}, 403)
        url = urlsplit(self.path)
        parts = [unquote(part) for part in url.path.strip("/").split("/")]
        self.query = {name: values[-1] for name, values in parse_qs(url.query).items()}
        try:
            if method == "GET" and parts[0] != "api":
                return self.page(parts)
            action = getattr(self, f"{method.lower()}_{parts[1]}", None) if len(parts) > 1 and parts[0] == "api" else None
            if action is None:
                self.close_connection = True
                return self.send_json({"error": "there is no such address"}, 404)
            return action(*parts[2:])
        except ConnectionError:
            self.close_connection = True
        except Exception as error:
            self.close_connection = True  # there may be parts of the request that nobody has read
            self.send_json({"error": self.explain(error)}, 400 if type(error) in KNOWN else 500)

    def explain(self, error):
        if type(error) is KeyError:
            return "that photo is no longer there"
        if type(error) in KNOWN or isinstance(error, ValueError):
            return str(error)
        traceback.print_exception(error)
        return brief(error)

    def page(self, parts):
        path = STATIC / ("/".join(parts) or "index.html")
        if path.suffix not in TYPES or not path.resolve().is_relative_to(STATIC) or not path.is_file():
            return self.send_json({"error": "there is no such page"}, 404)
        return self.send(path.read_bytes(), TYPES[path.suffix], Cache_Control="no-cache")

    # ---------------------------------------------------------------- photos

    def get_state(self):
        self.send_json(self.state())

    def state(self):
        photos, crop = self.server.bench.photos.sorted(), self.server.bench.photos.crop
        short = labels([photo.name for photo in photos])
        return {
            "photos": [
                {
                    "id": photo.id, "name": photo.name, "label": label, "wide": photo.wide, "tall": photo.tall,
                    "frame": crop.frames.get(photo.id), "moved": photo.centre is not None,
                }
                for photo, label in zip(photos, short)
            ],
            "crop": {
                "version": crop.version, "on": crop.on, "size": crop.size, "doubtful": crop.doubtful,
                "room": self.server.bench.photos.room, "automatic": self.server.bench.photos.on is None,
            },
        }  # fmt: skip

    def get_device(self):
        self.send_json({"device": self.server.bench.device(), "note": self.server.bench.note})

    def post_photos(self):
        name = Path(self.query.get("name", "")).stem or "photo"
        photo = self.server.bench.photos.add(name, self.body())
        self.send_json({"added": photo is not None})

    def delete_photos(self, key=None):
        self.server.bench.photos.remove(key)
        self.send_json(self.state())

    def get_photos(self, key, part):
        """A photo ("whole") or what is cut out of it ("piece"), at most `size` pixels across."""
        photos = self.server.bench.photos
        image = {"whole": photos.whole, "piece": photos.piece}[part](key)
        size = int(self.query.get("size", 0))
        if 0 < size < max(image.shape[:2]):
            shrink = size / max(image.shape[:2])
            wide, tall = (max(1, round(side * shrink)) for side in image.shape[1::-1])
            image = cv2.resize(image, (wide, tall), interpolation=cv2.INTER_AREA)
        # Ids are never used twice and a crop has a version of its own, so the browser may keep these
        data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        self.send(data, "image/jpeg", Cache_Control="private, max-age=86400, immutable")

    def post_crop(self):
        wish = json.loads(self.body())
        self.server.bench.photos.set_crop(wish["on"], wish["room"])
        self.send_json(self.state())

    def post_centre(self, key):
        self.server.bench.photos.move(key, json.loads(self.body())["centre"])
        self.send_json(self.state())

    def get_brightness(self):
        self.send_json(self.server.bench.brightness())

    # --------------------------------------------------------------- solving

    def post_outlines(self):
        wish = json.loads(self.body())
        self.send_json(self.server.bench.outlines(_level(wish), wish.get("detail", True)))

    def post_solve(self):
        """Answers with one line of JSON for each stage as it begins, and one for the result."""
        wish = json.loads(self.body())
        level, size = _level(wish), wish.get("size")
        if size and not (len(size) == 2 and all(type(side) is int and 0 < side <= 1000 for side in size)):
            raise ValueError("rows and columns must be whole numbers above 0")
        lines, gone = queue.Queue(), threading.Event()

        def tell(what, details):
            if gone.is_set():
                raise Stopped
            lines.put({"stage": what, "details": details})

        def work():
            try:
                lines.put({"answer": self.server.bench.solve(level, size, tell)})
            except Stopped:
                pass
            except Exception as error:
                lines.put({"error": self.explain(error)})
            lines.put(None)

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")  # the end of the answer is where the line goes dead
        self.end_headers()
        threading.Thread(target=work, daemon=True).start()
        try:
            while True:
                try:
                    line = lines.get(timeout=0.5)
                except queue.Empty:
                    line = {"stage": "still working"}  # also finds out whether anyone is listening
                if line is None:
                    break
                self.wfile.write(json.dumps(line, separators=(",", ":")).encode() + b"\n")
        finally:
            gone.set()

    def get_solution(self, form):
        bench = self.server.bench
        if form == "csv":
            body, kind = bench.table().encode("utf-8-sig"), "text/csv; charset=utf-8"
        elif form == "png":
            body, kind = bench.picture(), "image/png"
        else:
            raise ValueError("a solution comes as csv or png")
        self.send(body, kind, Content_Disposition=f'attachment; filename="solution.{form}"')


def _level(wish):
    level = float(wish["threshold"])
    if not 0 < level < 255:
        raise ValueError("the threshold must lie between 0 and 255")
    return level
