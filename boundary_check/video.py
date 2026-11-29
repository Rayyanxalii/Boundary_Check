"""Read frames from a match video (spec section 6.1).

The sampler visits every frame with `grab()`, which skips the expensive
decode, and only decodes (`retrieve()`) the frames it keeps. This is much
faster than seeking for each sample, and frame-accurate on every codec.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class VideoError(RuntimeError):
    """The video cannot be opened or read."""


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    frame_count: int  # from the file header; can be slightly off for some files
    width: int
    height: int

    @property
    def duration_sec(self) -> float:
        return self.frame_count / self.fps


def open_video(path: str | Path) -> cv2.VideoCapture:
    path = Path(path)
    if not path.is_file():
        raise VideoError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"OpenCV could not open the video: {path}")
    return cap


def probe(path: str | Path) -> VideoInfo:
    cap = open_video(path)
    try:
        return _info(cap, Path(path))
    finally:
        cap.release()


def _info(cap: cv2.VideoCapture, path: Path) -> VideoInfo:
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Every timestamp is frame_idx / fps, so a missing fps makes the whole run meaningless.
    if not fps or math.isnan(fps) or fps <= 0:
        raise VideoError(f"Video reports no frame rate: {path}")
    return VideoInfo(
        path=path,
        fps=fps,
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )


def sample_frames(path: str | Path, every_seconds: float = 1.0, start_sec: float | None = None,
                  end_sec: float | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_idx, timestamp_sec, frame) about once every `every_seconds`.

    Timestamps are seconds from the start of the file, whatever --start is,
    so later modules can seek straight to them.
    """
    if every_seconds <= 0:
        raise ValueError("every_seconds must be > 0")
    cap = open_video(path)
    try:
        info = _info(cap, Path(path))
        # round() keeps 29.97 fps at a step of 30 frames: under 0.1% drift, and
        # the timestamps stay exact because they come from the frame index.
        step = max(1, round(info.fps * every_seconds))

        start_frame = 0
        if start_sec:
            start_frame = round(start_sec * info.fps)
            # One seek is fine; seeking for every sample is slow and inaccurate.
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            # Read back where the decoder actually landed, in case it differs.
            start_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        end_frame = None if end_sec is None else math.floor(end_sec * info.fps)

        frame_idx = start_frame
        while end_frame is None or frame_idx <= end_frame:
            if not cap.grab():
                break  # end of file
            if (frame_idx - start_frame) % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield frame_idx, frame_idx / info.fps, frame
            frame_idx += 1
    finally:
        cap.release()


def read_frame_at(path: str | Path, timestamp_sec: float) -> np.ndarray:
    """Return the single frame shown at `timestamp_sec` (used by the calibration tool)."""
    cap = open_video(path)
    try:
        info = _info(cap, Path(path))
        target = round(timestamp_sec * info.fps)
        if info.frame_count > 0 and target >= info.frame_count:
            raise VideoError(f"{timestamp_sec:.1f}s is past the end of the video "
                             f"({info.duration_sec:.1f}s long)")
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok:
            raise VideoError(f"Could not read a frame at {timestamp_sec:.1f}s")
        return frame
    finally:
        cap.release()
