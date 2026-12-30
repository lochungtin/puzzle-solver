"""The CPU engine. It does the heavy work on all CPU cores, with code compiled by Numba.

An engine is a package with the names in __all__. solver/gpu has the same ones.
"""

import os

from .beam import beam
from .matching import Scores
from .outlines import measure, trace
from .pictures import Gallery

# What the shared code uses of an engine
__all__ = [
    "NAME",
    "ON_DEMAND",
    "Gallery",
    "OutOfMemory",
    "Scores",
    "Trouble",
    "beam",
    "measure",
    "start",
    "trace",
    "wait",
]

NAME = "cpu"
ON_DEMAND = True  # the beam search and repair score joints when they need them
OutOfMemory = MemoryError
Trouble = ()  # there is nothing to fall back on


def start(settings):
    """Say who is going to work."""
    return f"CPU, {os.cpu_count()} threads"


def wait():
    """Nothing to wait for: here, work is done when a function returns."""
