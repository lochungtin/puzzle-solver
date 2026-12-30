"""Choose who does the heavy work: the graphics card if there is a usable one, else the CPU.

Both engines are packages with the same functions, solver/gpu and solver/cpu, so nothing else
in the solver has to know which one it got.
"""

import ctypes
import importlib
import sys


class NoGPU(Exception):
    """Why the graphics card cannot be used."""


def brief(error):
    """An error in one line. Some of them list whole folders."""
    return f"{type(error).__name__}: {str(error).strip().partition(chr(10))[0]}"


def start(name, settings):
    """(engine, description). Raises NoGPU, with the reason, if the GPU is asked for in vain."""
    if name == "cpu":
        engine = importlib.import_module(".cpu", __package__)
        return engine, engine.start(settings)
    # Look for the driver first. That takes no time, while loading CuPy takes half a second.
    try:
        ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError:
        raise NoGPU("there is no NVIDIA driver") from None
    try:
        engine = importlib.import_module(".gpu", __package__)
        return engine, engine.start(settings)
    except ImportError as error:
        raise NoGPU(f"CuPy cannot be loaded. {brief(error)}") from error
    except Exception as error:  # whatever it is, the CPU can take over
        if "nvrtc" in str(error):  # the part of the toolkit that compiles the GPU code
            raise NoGPU("the CUDA 12 toolkit is not installed") from error
        raise NoGPU(brief(error)) from error
