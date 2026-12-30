"""Write PNG files quickly, by compressing strips of the image on every CPU core."""

import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

STRIPS = 24


def write_png(path, image):
    """Save a (rows, columns, blue-green-red) image of bytes."""
    tall, wide = image.shape[:2]
    rows = image[..., ::-1]

    def strip(k):
        """One stretch of rows, each stored as its difference from the row above."""
        top, bottom = tall * k // STRIPS, tall * (k + 1) // STRIPS
        here = rows[top:bottom].reshape(bottom - top, 3 * wide)
        lines = np.empty((bottom - top, 1 + 3 * wide), np.uint8)
        lines[:, 0] = 2  # the PNG name for "difference from the row above"
        np.subtract(here[1:], here[:-1], out=lines[1:, 1:])
        if len(here):
            lines[0, 1:] = here[0] - (rows[top - 1].reshape(-1) if top else 0)
        packer = zlib.compressobj(1, zlib.DEFLATED, -15, 9, zlib.Z_RLE)
        end = zlib.Z_FINISH if k == STRIPS - 1 else zlib.Z_SYNC_FLUSH
        return packer.compress(lines) + packer.flush(end), zlib.adler32(lines), lines.size

    with ThreadPoolExecutor() as pool:
        strips = list(pool.map(strip, range(STRIPS)))
    check = 1
    for _, part, size in strips:
        check = _join_checksums(check, part, size)
    data = b"\x78\x01" + b"".join(packed for packed, _, _ in strips) + struct.pack(">I", check)
    header = struct.pack(">IIBBBBB", wide, tall, 8, 2, 0, 0, 0)
    chunks = _chunk(b"IHDR", header) + _chunk(b"IDAT", data) + _chunk(b"IEND", b"")
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunks)


def _join_checksums(a, b, size):
    """Adler-32 of two stretches of data laid end to end; `size` is the second's length."""
    low = (a & 0xFFFF) + (b & 0xFFFF) - 1
    high = (a >> 16) + (b >> 16) + size * ((a & 0xFFFF) - 1)
    return high % 65521 << 16 | low % 65521


def _chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
