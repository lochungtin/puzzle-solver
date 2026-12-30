"""Share work out over the CPU cores.

Compiled code, OpenCV and NumPy let other threads run while they work, so plain threads
are enough. They cost less to start than processes and need no copies of the photos.
"""

import os
from concurrent.futures import ThreadPoolExecutor

from numba.core import event

_pool = ThreadPoolExecutor(os.cpu_count())


class _Notice(event.Listener):
    """Tells the user what the long silence of a first run is about."""

    given = False

    def on_start(self, _):
        if not self.given:
            print("Compiling code for this processor. This takes some seconds, but only once.", flush=True)
            self.given = True

    def on_end(self, _):
        pass


event.register("numba:compile", _Notice())  # not sent if the code comes from Numba's cache


def on_every_core(work, *lists):
    """[work(a, b, ...) for a, b, ... in zip(*lists)], several at a time."""
    return list(_pool.map(work, *lists))


def in_parts(work, count, size):
    """Calls work(start, stop) for every stretch of `size` out of `count`, several at a time."""
    if count <= size:
        work(0, count)
    else:
        on_every_core(lambda start: work(start, min(start + size, count)), range(0, count, size))
