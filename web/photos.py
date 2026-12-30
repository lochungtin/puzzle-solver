"""The uploaded photos, and the part of each one that the solver gets to see."""

import hashlib
import re
import secrets
import tempfile
import threading
from dataclasses import dataclass

import cv2
import numpy as np

LOOK = 800  # photos are made this small, in pixels across, to find the piece
KEEP = 2 * 2**30  # bytes of decoded photos to keep at hand; the rest are decoded each time
NEEDED = 0.6  # crop by itself if that leaves less than this share of the usual photo
ODD = 1.6  # a piece this many times larger or smaller than usual is probably not a piece


@dataclass
class Photo:
    id: str
    name: str
    place: tuple  # where its file starts in the store, and its size
    wide: int
    tall: int
    box: tuple | None  # left, top, wide, tall of the piece, if one was found
    centre: tuple | None = None  # of the crop, if moved by hand


@dataclass(frozen=True)
class Crop:
    """What to cut out of each photo, worked out from all of them together."""

    version: str  # changes whenever any photo would come out differently
    on: bool
    size: int  # pixels across; the same for every photo that is large enough
    frames: dict  # id -> (left, top, wide, tall)
    doubtful: list  # ids of photos in which the piece was not found, or has an odd size


def find_piece(image):
    """(left, top, wide, tall) of the largest light thing, or None.

    Things that touch the edge of the photo only count if there is nothing else.
    """
    shrink = max(1.0, max(image.shape[:2]) / LOOK)
    size = [max(1, round(side / shrink)) for side in image.shape[1::-1]]
    gray = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    _, light = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if light.all() or not light.any() or gray[light > 0].mean() - gray[light == 0].mean() < 20:
        return None  # nothing stands out
    x, y, wide, tall, area = cv2.connectedComponentsWithStats(light)[2][1:].T
    inside = (x > 0) & (y > 0) & (x + wide < size[0]) & (y + tall < size[1])
    best = int(np.where(inside, area, 0).argmax() if inside.any() else area.argmax())
    if area[best] < 0.001 * light.size:
        return None
    return tuple(round(float(v[best]) * shrink) for v in (x, y, wide, tall))


def decode(data):
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise ValueError("this is not a picture that can be read")
    return image


def sort_key(name):
    """Sorts "piece 9" before "piece 10"."""
    return [(int(part), "") if part.isdigit() else (-1, part.lower()) for part in re.split(r"(\d+)", name)]


def labels(names):
    """The names without what they all start with, so that they fit on a small picture."""
    if len(names) < 2:
        return list(names)
    low, high = min(names), max(names)
    same = next((i for i, (a, b) in enumerate(zip(low, high)) if a != b), min(len(low), len(high)))
    while same and names[0][same - 1].isdigit():  # do not cut a number in half
        same -= 1
    return [name[same:] or name for name in names]


class Photos:
    """The uploaded files are kept one after the other in a single temporary file. The operating
    system deletes it when the program ends, even if it is killed."""

    def __init__(self):
        self.store = tempfile.TemporaryFile()  # noqa: SIM115
        self.lock = threading.RLock()
        self.all = {}  # id -> Photo, sorted by name when asked for
        self.seen = {}  # what the file contains, hashed -> id
        self.on = None  # crop or not; None leaves it to the photos
        self.room = 0.08  # space around the largest piece, as a share of its size
        self.kept, self.held = {}, 0  # id -> (frame, pixels), and how many bytes that is
        self._crop = None

    def close(self):
        self.store.close()

    # -------------------------------------------------------------- the list

    def add(self, name, data):
        """The new Photo, or None if the same file is there already. ValueError if it is no picture."""
        mark = hashlib.sha256(data).digest()
        with self.lock:
            if mark in self.seen:
                return None
        image = decode(data)
        (tall, wide), box, key = image.shape[:2], find_piece(image), secrets.token_hex(6)
        with self.lock:
            if mark in self.seen:  # sent twice at the same moment
                return None
            photo = Photo(key, "", (self.store.seek(0, 2), len(data)), wide, tall, box)
            self.store.write(data)
            taken, photo.name, again = {other.name for other in self.all.values()}, name, 2
            while photo.name in taken:
                photo.name, again = f"{name} ({again})", again + 1
            self.all[key], self.seen[mark] = photo, key
            self._crop = None
        return photo

    def remove(self, key=None):
        """Forget one photo, or all of them."""
        with self.lock:
            gone = list(self.all) if key is None else [key]
            for one in gone:
                del self.all[one]
            self.seen = {mark: other for mark, other in self.seen.items() if other in self.all}
            self._crop = None
            if not self.all:
                self.on = None
                self.store.truncate(0)

    def sorted(self):
        with self.lock:
            return sorted(self.all.values(), key=lambda photo: sort_key(photo.name))

    # -------------------------------------------------------------- cropping

    def set_crop(self, on, room):
        with self.lock:
            self.on, self.room = bool(on), min(max(float(room), 0.02), 1.0)
            self._crop = None

    def move(self, key, centre):
        """Put the crop of one photo somewhere else, or back where the piece was found."""
        with self.lock:
            self.all[key].centre = None if centre is None else (float(centre[0]), float(centre[1]))
            self._crop = None

    @property
    def crop(self) -> Crop:
        with self.lock:
            if self._crop is None:
                self._crop = self._plan()
                # most photos are often cut as before
                self.kept = {key: kept for key, kept in self.kept.items() if self._crop.frames.get(key) == kept[0]}
                self.held = sum(image.nbytes for _, image in self.kept.values())
            return self._crop

    def _plan(self):
        photos = self.sorted()
        spans = {photo.id: max(photo.box[2:]) for photo in photos if photo.box}
        usual = float(np.median(list(spans.values()) or [0]))
        fair = {key: span for key, span in spans.items() if usual / ODD <= span <= usual * ODD}
        size = 2 * int(np.ceil(max(fair.values(), default=0) * (1 + 2 * self.room) / 2))
        area = float(np.median([photo.wide * photo.tall for photo in photos] or [1]))
        on = bool(size) and (size**2 < NEEDED * area if self.on is None else self.on)
        frames = {photo.id: _frame(photo, size) if on else (0, 0, photo.wide, photo.tall) for photo in photos}
        version = hashlib.sha256(repr(sorted(frames.items())).encode()).hexdigest()[:12]
        doubtful = [photo.id for photo in photos if photo.id not in fair and photo.centre is None]
        return Crop(version, on, size, frames, doubtful)

    # ---------------------------------------------------------------- pixels

    def whole(self, key):
        """The photo as it was uploaded."""
        with self.lock:
            start, size = self.all[key].place
            self.store.seek(start)
            data = self.store.read(size)
        return decode(data)

    def piece(self, key):
        """The part of the photo that the solver sees."""
        with self.lock:
            x, y, wide, tall = frame = self.crop.frames[key]
            if key in self.kept:
                return self.kept[key][1]
        image = np.array(self.whole(key)[y : y + tall, x : x + wide], order="C")
        with self.lock:
            fits = self.held + image.nbytes <= KEEP
            if fits and key not in self.kept and self.crop.frames.get(key) == frame:
                self.kept[key] = (frame, image)
                self.held += image.nbytes
        return image


def _frame(photo, size):
    """A square around the piece, pushed back inside if it sticks out of the photo."""
    if photo.centre:
        x, y = photo.centre
    elif photo.box:
        x, y = photo.box[0] + photo.box[2] / 2, photo.box[1] + photo.box[3] / 2
    else:
        x, y = photo.wide / 2, photo.tall / 2
    wide, tall = min(size, photo.wide), min(size, photo.tall)
    left = min(max(round(x - wide / 2), 0), photo.wide - wide)
    top = min(max(round(y - tall / 2), 0), photo.tall - tall)
    return left, top, wide, tall
