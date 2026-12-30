"""Share work out over the CPU cores.

Compiled code, OpenCV and NumPy let other threads run while they work, so plain threads
are enough. They cost less to start than processes and need no copies of the photos.
"""

import os
from concurrent.futures import ThreadPoolExecutor

_pool = ThreadPoolExecutor(os.cpu_count())


def on_every_core(work, *lists):
    """[work(a, b, ...) for a, b, ... in zip(*lists)], several at a time."""
    return list(_pool.map(work, *lists))
