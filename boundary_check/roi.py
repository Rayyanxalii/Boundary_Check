"""Crop the scoreboard boxes out of a frame (spec section 6.2).

Boxes are drawn once at the broadcaster's `reference_resolution`. A video at a
different resolution (say 720p instead of 1080p) gets the boxes scaled to fit.
"""

from __future__ import annotations

import numpy as np

from .config import Box, Broadcaster


def scale_box(box: Box, ref_res: tuple[int, int], actual_res: tuple[int, int]) -> Box:
    """Scale (x, y, w, h) from the reference resolution to the video's resolution."""
    if ref_res == actual_res:
        return box
    sx = actual_res[0] / ref_res[0]
    sy = actual_res[1] / ref_res[1]
    x, y, w, h = box
    return (round(x * sx), round(y * sy), max(1, round(w * sx)), max(1, round(h * sy)))


def clamp_box(box: Box, width: int, height: int) -> Box | None:
    """Cut the box down to the image. Returns None if nothing is left."""
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def crop(frame: np.ndarray, box: Box) -> np.ndarray:
    """Return a copy of the box's pixels.

    A copy (not a view) so a cached crop never keeps the whole frame alive,
    and so later processing can't write back into the frame by accident.
    """
    height, width = frame.shape[:2]
    clamped = clamp_box(box, width, height)
    if clamped is None:
        raise ValueError(f"Box {box} lies completely outside the {width}x{height} frame. "
                         f"Recalibrate this broadcaster.")
    x, y, w, h = clamped
    return frame[y:y + h, x:x + w].copy()


def video_boxes(broadcaster: Broadcaster, width: int, height: int) -> tuple[Box, Box | None]:
    """The score and overs boxes in this video's pixel space."""
    if broadcaster.score_box is None:
        raise ValueError(f"Broadcaster '{broadcaster.name}' has no score_box. "
                         f"Run tools/calibrate_roi.py first.")
    ref = broadcaster.reference_resolution
    actual = (width, height)
    score = scale_box(broadcaster.score_box, ref, actual)
    overs = None if broadcaster.overs_box is None else scale_box(broadcaster.overs_box, ref, actual)
    return score, overs
