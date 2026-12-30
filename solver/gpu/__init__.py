"""The GPU engine. It does the heavy work on an NVIDIA card, by way of CuPy.

An engine is a package with the names in __all__. solver/cpu has the same ones.
"""

import cupy as cp

from .beam import beam
from .kernels import kernels, wait
from .matching import Scores
from .outlines import TooLarge, measure, trace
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

NAME = "gpu"
ON_DEMAND = False  # the beam search and repair need every joint scored beforehand
OutOfMemory = cp.cuda.memory.OutOfMemoryError
# What can go wrong on the card halfway through
Trouble = (TooLarge, OutOfMemory, cp.cuda.runtime.CUDARuntimeError, cp.cuda.driver.CUDADriverError)


def start(settings):
    """Get ready and say who is going to work. Fails if there is no usable card."""
    kernels(settings).load()
    card = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return f"GPU, {card['name'].decode()}"
