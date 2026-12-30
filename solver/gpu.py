"""Compiles the kernels in cuda/ and launches them."""

from functools import lru_cache
from pathlib import Path

import cupy as cp
import numpy as np

from .settings import Settings

SOURCE = Path(__file__).parent / "cuda"
FILES = ("common", "outline", "corners", "match", "beam", "picture")


class Kernels:
    """The compiled kernels for one group of settings.

    run.name(blocks, threads per block, arguments...) launches one. Launches return at
    once and run in order; only wait() or copying a result back to the host waits.
    """

    def __init__(self, macros):
        source = "\n".join((SOURCE / f"{name}.cu").read_text(encoding="utf-8") for name in FILES)
        options = ("-use_fast_math", *(f"-D{name}={value}" for name, value in macros))
        # CuPy keeps the compiled result on disk, so only the first run ever is slow
        self.module = cp.RawModule(code=source, options=options)

    def load(self):
        """Compile now, or read back what an earlier run compiled, not at the first launch."""
        self.module.compile()

    def __getattr__(self, name):
        kernel = self.module.get_function(name)

        def launch(blocks, threads, *args):
            if blocks > 0:
                kernel((int(blocks),), (threads,), tuple(_plain(a) for a in args))

        setattr(self, name, launch)
        return launch


def _plain(value):
    """Kernels take 4-byte numbers; CuPy would pass Python numbers as 8 bytes."""
    if value is None:
        return np.uint64(0)  # a null pointer
    if isinstance(value, (bool, int, np.integer)):
        return np.int32(value)
    if isinstance(value, (float, np.floating)):
        return np.float32(value)
    return value


@lru_cache(maxsize=8)
def _kernels(macros):
    return Kernels(macros)


def kernels(settings: Settings) -> Kernels:
    return _kernels(
        (
            ("OUTLINE", settings.outline_points),
            ("CURVE", settings.curve_points),
            ("REACH", settings.corner_reach),
            ("WINDOW", settings.icp_window),
            ("ROUNDS", settings.icp_rounds),
            ("BAND", settings.dtw_band),
        )
    )


def wait():
    cp.cuda.get_current_stream().synchronize()


def groups(count, size):
    """How many groups of `size` cover `count` items."""
    return -(-int(count) // size)
