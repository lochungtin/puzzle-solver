"""Stage 1: photo -> one closed, clockwise outline."""

import cv2
import numpy as np
from skimage.measure import find_contours

from .settings import Settings


def resample(points, n):
    """n points evenly spaced along an open path, both ends included."""
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.r_[0.0, np.cumsum(step)]
    at = np.linspace(0.0, along[-1], n)
    return np.c_[np.interp(at, along, points[:, 0]), np.interp(at, along, points[:, 1])]


def resample_closed(points, n):
    return resample(np.r_[points, points[:1]], n + 1)[:-1]


def smooth_closed(points, sigma):
    if sigma <= 0:
        return points
    reach = int(4 * sigma) + 1
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    wrapped = np.r_[points[-reach:], points, points[:reach]]
    return np.c_[
        np.convolve(wrapped[:, 0], kernel, "valid"),
        np.convolve(wrapped[:, 1], kernel, "valid"),
    ]


def signed_area(points):
    """Positive when the points run clockwise on screen (y pointing down)."""
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def tidy(points, settings: Settings):
    """Any closed outline -> clockwise, evenly spaced, lightly smoothed."""
    if signed_area(points) < 0:
        points = points[::-1]
    return smooth_closed(resample_closed(points, settings.outline_points), settings.outline_smooth)


def trace(gray, settings: Settings):
    """Outline of the piece in a grey photo, in (x, y) pixels.

    The cut sits just above the background. An automatic cut lands near the grey
    of the piece's side wall and flips between the wall and the top face.
    """
    blurred = cv2.GaussianBlur(gray, (3, 3), 0).astype(float)
    found = find_contours(blurred, settings.threshold)
    if not found:
        raise ValueError("no outline found")
    found.sort(key=len, reverse=True)
    best = found[0]
    if not np.allclose(best[0], best[-1]):
        raise ValueError("the piece touches the edge of the image")
    if len(found) > 1 and len(found[1]) > 0.5 * len(best):
        raise ValueError("more than one large outline")
    return tidy(best[:-1, ::-1], settings)
