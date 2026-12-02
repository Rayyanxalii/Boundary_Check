"""Pass 1 of find-then-follow: find the scoreboard in a video, once.

Looks at frames spread across the whole video, OCRs a horizontal strip of each
(the bottom 30%; other strips only if nothing was found), and lets `locate()`
decide where the score is. The result is saved next to the run's outputs, so
running the same video again skips this pass.

The frames are looked at in batches (`find_batch_frames`, 10): each batch is
spread over the whole video, the next batch fills the gaps between the earlier
ones, and the search stops at the first batch after which `locate()` finds the
scoreboard. At most `find_frames` (40) frames are used, as before. OCR on a
whole strip is slow (~2.5 s per frame at 720p), and on the test videos the
scoreboard was found in the first 10 frames, so this is about 4x faster.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Settings
from .locate import FrameText, Layout, LocateResult, TextPiece, locate
from .ocr import TextDetector
from .situation import ChaseText, chase_text
from .video import probe, read_frame_at

SCOREBOARD_FILE = "scoreboard.json"
CHECK_IMAGE = "scoreboard_found.png"
# Text on small videos (e.g. 640x360) is tiny; strips are enlarged to the
# size they would have in a 720p frame before OCR, which finds small text badly.
MIN_FRAME_HEIGHT = 720


@dataclass
class FindResult:
    located: LocateResult
    band: tuple[float, float] | None      # the strip where it was found
    frame_size: tuple[int, int]
    # The OCR'd text of every sampled frame in that strip. situation.py reads the
    # chase graphic from it, so the match situation costs no extra OCR.
    frames: tuple[FrameText, ...] = ()


def sample_times(duration: float, n: int, start: float | None = None,
                 end: float | None = None) -> list[float]:
    """`n` moments spread evenly over [start, end]: the middle of n equal slices."""
    first = start or 0.0
    last = duration if end is None else min(end, duration)
    span = max(0.0, last - first)
    return [round(first + span * (i + 0.5) / n, 2) for i in range(n)]


def strip_text(frame: np.ndarray, band: tuple[float, float], detector: TextDetector) -> tuple[TextPiece, ...]:
    """All text in one horizontal strip, with boxes in full-frame pixels."""
    height = frame.shape[0]
    # round(), not int(): 360 * 0.7 is 251.99999... in floating point
    top, bottom = round(height * band[0]), round(height * band[1])
    strip = frame[top:bottom]
    scale = max(1.0, MIN_FRAME_HEIGHT / height)
    if scale > 1:
        strip = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    pieces = []
    for (x, y, w, h), text, conf in detector.detect(strip):
        box = (round(x / scale), round(y / scale) + top, max(1, round(w / scale)), max(1, round(h / scale)))
        pieces.append(TextPiece(box, text, conf))
    return tuple(pieces)


def batches(times: list[float], batch_size: int) -> list[list[float]]:
    """Split the sample times into batches that are each spread over the whole video.

    With 40 times and batches of 10: batch 1 takes times 0, 4, 8, ...; batch 2
    takes 1, 5, 9, ..., the gaps between batch 1's; and so on. All batches
    together are exactly `times`. batch_size 0 (or >= len) = one batch.
    """
    if batch_size <= 0 or batch_size >= len(times):
        return [list(times)]
    n_batches = -(-len(times) // batch_size)          # rounded up
    return [times[k::n_batches] for k in range(n_batches)]


def find_scoreboard(video: Path, detector: TextDetector, settings: Settings,
                    start_sec: float | None = None, end_sec: float | None = None,
                    progress=print) -> FindResult:
    info = probe(video)
    size = (info.width, info.height)
    times = sample_times(info.duration_sec, settings.find_frames, start_sec, end_sec)
    result = LocateResult(message="No search strips are configured (search_bands).")

    for band in settings.search_bands:
        frames: list[FrameText] = []
        for n, batch in enumerate(batches(times, settings.find_batch_frames), start=1):
            progress(f"Finding the scoreboard: OCR on {len(batch)} more frames (batch {n}, "
                     f"strip {band[0]:.0%}-{band[1]:.0%} of the height) ...")
            frames += [FrameText(ts, strip_text(read_frame_at(video, ts), band, detector))
                       for ts in batch]
            frames.sort(key=lambda f: f.ts)           # locate() reads them in time order
            # "Found" is locate()'s normal test on all frames so far: the score seen in
            # at least 3 of them, in one place, only going up. One sighting is never
            # enough: a bowler's figures ("McCOY 1-0") look like a score too.
            result = locate(frames, size)
            if result.found:
                progress(f"  found after {len(frames)} of up to {len(times)} frames")
                return FindResult(result, band, size, tuple(frames))
    return FindResult(result, None, size)


# --------------------------------------------------------- saving and reusing

def save_found(found: FindResult, video: Path, out_dir: Path) -> Path:
    """Save the layouts, with a fingerprint of the video, for the next run.

    The chase graphic read from each frame (situation.py) is saved too, so a
    later run can work out the match situation without OCR'ing any frame.
    """
    stat = video.stat()
    data = {
        "video": str(video.resolve()),
        "size_bytes": stat.st_size,
        "modified": stat.st_mtime,
        "frame_size": list(found.frame_size),
        "band": list(found.band) if found.band else None,
        "layouts": [asdict(layout) for layout in found.located.layouts],
        "chase": [asdict(chase_text(frame)) for frame in found.frames],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SCOREBOARD_FILE
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def load_found(video: Path, out_dir: Path) -> list[Layout] | None:
    """The layouts found earlier for this exact video file, or None.

    The video's path, size and modification time must all match, so a
    different or edited video is always searched again.
    """
    data = _load_saved(video, out_dir)
    if data is None:
        return None
    try:
        return [_layout_from_dict(d) for d in data["layouts"]] or None
    except (ValueError, KeyError, TypeError):
        return None   # unreadable or from an older version: just search again


def load_chase(video: Path, out_dir: Path) -> list[ChaseText] | None:
    """The chase-graphic readings saved with the layouts, or None (also for a
    scoreboard.json from before they were saved: then a few frames are OCR'd)."""
    data = _load_saved(video, out_dir)
    if data is None:
        return None
    try:
        return [ChaseText(**d) for d in data["chase"]]
    except (ValueError, KeyError, TypeError):
        return None


def _load_saved(video: Path, out_dir: Path) -> dict | None:
    path = out_dir / SCOREBOARD_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        stat = video.stat()
        if (data["video"] != str(video.resolve()) or data["size_bytes"] != stat.st_size
                or data["modified"] != stat.st_mtime):
            return None
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _layout_from_dict(d: dict) -> Layout:
    return Layout(
        score_box=tuple(d["score_box"]),
        overs_box=tuple(d["overs_box"]) if d["overs_box"] else None,
        overs_in_score_box=bool(d["overs_in_score_box"]),
        score_format=d["score_format"],
        frames_seen=int(d["frames_seen"]),
        consistency=float(d["consistency"]),
        examples=tuple(d["examples"]),
        example_ts=float(d.get("example_ts", 0.0)),
    )


# ---------------------------------------------------------------- check image

COLOURS = [(0, 200, 0), (0, 140, 255), (255, 0, 255)]   # BGR: green, orange, magenta


def write_check_image(video: Path, layouts: list[Layout], out_dir: Path) -> Path:
    """A frame from the video with every found box drawn and labelled."""
    frame = read_frame_at(video, layouts[0].example_ts).copy()
    for n, layout in enumerate(layouts):
        colour = COLOURS[n % len(COLOURS)]
        boxes = [("score+overs" if layout.overs_in_score_box else "score", layout.score_box)]
        if layout.overs_box:
            boxes.append(("overs", layout.overs_box))
        for name, (x, y, w, h) in boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            label = f"{n + 1}: {name}"
            # Layouts often sit on the same line, so their labels would
            # overlap: the main layout's goes above its box, the others below.
            above = (n == 0 and y > 20) or y + h + 20 > frame.shape[0]
            ty = y - 6 if above else y + h + 16
            cv2.putText(frame, label, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CHECK_IMAGE
    cv2.imwrite(str(path), frame)
    return path


def describe(layouts: list[Layout]) -> str:
    lines = []
    for n, layout in enumerate(layouts, start=1):
        where = "overs in the same box" if layout.overs_in_score_box else \
            f"overs box {list(layout.overs_box)}" if layout.overs_box else "no overs"
        lines.append(f"  layout {n}: score box {list(layout.score_box)}, {where}, "
                     f"{layout.score_format}, seen in {layout.frames_seen} frames, "
                     f"e.g. {', '.join(repr(e) for e in layout.examples[:3])}")
    return "\n".join(lines)
