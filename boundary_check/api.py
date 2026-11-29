"""Use the module from Python: one function call instead of the command line.

    from boundary_check import detect_boundaries

    balls = detect_boundaries("match.mp4", first_innings=2)
    for ball in balls:
        if ball["label"] != "NO BOUNDARY":
            print(ball["over"], ball["label"], ball["estimated_ball_time"])

Each ball is a dict with the same fields as balls.json (`output.BALL_FIELDS`).
The command line (`python -m boundary_check run`) calls the same
`run_boundary_check()`, so both always behave the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .config import DEFAULT_CONFIG_PATH, ConfigError, Settings, load_config
from .timeutil import parse_timestamp

if TYPE_CHECKING:  # only for type hints; the real imports are deferred (heavy)
    from .pipeline import RunResult


class BoundaryCheckError(RuntimeError):
    """The run could not be done: bad input, missing OCR, unreadable video,
    or a scoreboard that could not be found. The message says what to do."""


@dataclass
class BoundaryCheckResult:
    balls: list[dict]          # one dict per delivery, the same fields as balls.json
    run: RunResult             # everything else: readings, score events, timings
    scoreboard_source: str     # how the scoreboard was located
    summary: str               # the text of summary.txt


def detect_boundaries(video: str | Path, *, first_innings: int = 1,
                      out_dir: str | Path | None = None,
                      start: float | str | None = None, end: float | str | None = None,
                      broadcaster: str | None = None, config: str | Path | None = None,
                      find_again: bool = False, debug: bool = False, engine=None,
                      progress: Callable[[str], None] | None = None) -> list[dict]:
    """Detect boundaries in a match video and return one dict per ball.

    Arguments (all optional except `video`):
      first_innings  the innings the video starts in (2 for a video of the chase)
      out_dir        also write balls.json, balls.csv, summary.txt ... here, and
                     remember the found scoreboard so the next call skips finding it
      start, end     only read part of the video: seconds (300) or "HH:MM:SS"
      broadcaster    use boxes calibrated by hand (from the config) instead of
                     finding the scoreboard automatically
      config         another settings file (default: config/broadcasters.yaml)
      find_again     search for the scoreboard even if out_dir has a saved one
      debug          also save readings.csv and every OCR'd crop (needs out_dir)
      engine         an OCR engine to reuse; loading EasyOCR takes a few
                     seconds, so pass one when processing many videos
                     (`boundary_check.ocr.make_engine(settings)`)
      progress       a function for progress messages, e.g. print (default: quiet)

    Raises BoundaryCheckError if the run cannot be done.
    """
    return run_boundary_check(
        video, first_innings=first_innings, out_dir=out_dir, start=start, end=end,
        broadcaster=broadcaster, config=config, find_again=find_again, debug=debug,
        engine=engine, progress=progress).balls


def run_boundary_check(video: str | Path, *, first_innings: int = 1,
                       out_dir: str | Path | None = None,
                       start: float | str | None = None, end: float | str | None = None,
                       broadcaster: str | None = None, config: str | Path | None = None,
                       find_again: bool = False, debug: bool = False, engine=None,
                       progress: Callable[[str], None] | None = None) -> BoundaryCheckResult:
    """Like detect_boundaries(), but returns everything (see BoundaryCheckResult)."""
    log = progress or (lambda message: None)
    video = Path(video)
    out = Path(out_dir) if out_dir is not None else None
    start_sec, end_sec = _seconds(start, "start"), _seconds(end, "end")

    # Check every input before loading anything heavy.
    try:
        settings_file = load_config(config or DEFAULT_CONFIG_PATH)
        calibrated = settings_file.broadcaster(broadcaster) if broadcaster else None
    except ConfigError as exc:
        raise BoundaryCheckError(f"Config error: {exc}") from exc
    if not video.is_file():
        raise BoundaryCheckError(f"Video not found: {video}")
    if start_sec is not None and end_sec is not None and end_sec <= start_sec:
        raise BoundaryCheckError("The end time must be later than the start time.")
    if first_innings not in (1, 2, 3, 4):
        raise BoundaryCheckError("first_innings must be 1, 2, 3 or 4.")
    if calibrated is not None and calibrated.score_box is None:
        raise BoundaryCheckError(f"Broadcaster '{calibrated.name}' has no score_box yet. "
                                 "Run tools/calibrate_roi.py first.")
    if debug and out is None:
        raise BoundaryCheckError("debug needs an output folder (the crops are saved there).")

    # Imported here so that checking inputs (and --help) stays fast.
    from .ocr import OcrError, make_engine
    from .output import ball_to_dict, summary_text, write_run_outputs
    from .pipeline import detect
    from .video import VideoError

    settings = settings_file.settings
    if engine is None:
        try:
            engine = make_engine(settings)
        except OcrError as exc:
            raise BoundaryCheckError(f"OCR error: {exc}") from exc

    try:
        if calibrated is not None:
            scoreboard = calibrated
            source = f"boxes calibrated by hand for broadcaster '{calibrated.name}'"
        else:
            scoreboard, source = _find_or_reuse(video, out, engine, settings, start_sec, end_sec,
                                                find_again, log)
        log(f"Reading the scoreboard in {video} every second ...")
        result = detect(video, scoreboard, settings, engine, start_sec, end_sec,
                        crops_dir=out / "crops" if debug else None,
                        first_innings=first_innings, show_progress=progress is not None)
    except (VideoError, ValueError) as exc:
        raise BoundaryCheckError(f"Error: {exc}") from exc

    every = settings.sample_every_seconds
    if out is not None:
        summary = write_run_outputs(result, out, source, every, debug)
    else:
        summary = summary_text(result, source, every)
    return BoundaryCheckResult([ball_to_dict(b) for b in result.balls], result, source, summary)


def _find_or_reuse(video: Path, out: Path | None, engine, settings: Settings,
                   start_sec: float | None, end_sec: float | None, find_again: bool,
                   log: Callable[[str], None]):
    """Pass 1: find the scoreboard, or reuse what an earlier run saved in `out`.

    Returns (layouts, description of where they came from).
    """
    from .find import (CHECK_IMAGE, SCOREBOARD_FILE, describe, find_scoreboard, load_found,
                       save_found, write_check_image)
    from .pipeline import layouts_from_found

    if not hasattr(engine, "detect"):
        raise BoundaryCheckError("Finding the scoreboard automatically needs EasyOCR "
                                 "(ocr_engine: easyocr). Use it, or calibrate by hand and "
                                 "pass a broadcaster.")

    layouts = load_found(video, out) if out is not None and not find_again else None
    if layouts:
        log(f"Using the scoreboard found by an earlier run ({out / SCOREBOARD_FILE}). "
            "Add --find-again (or find_again=True) to search again.")
    else:
        found = find_scoreboard(video, engine, settings, start_sec, end_sec, progress=log)
        if not found.located.found:
            raise BoundaryCheckError(
                f"Could not find the scoreboard automatically. {found.located.message}\n"
                "Calibrate it by hand with tools/calibrate_roi.py and pass --broadcaster.")
        layouts = found.located.layouts
        if out is not None:
            save_found(found, video, out)

    log("Scoreboard found:")
    log(describe(layouts))
    if out is not None:
        check = write_check_image(video, layouts, out)
        log(f"Check that the boxes sit on the score: {check}")
    source = f"found automatically, {len(layouts)} layout(s)"
    if out is not None:
        source += f" (see {CHECK_IMAGE} and {SCOREBOARD_FILE})"
    return layouts_from_found(layouts), source


def _seconds(value: float | str | None, name: str) -> float | None:
    """Accept 300, 300.0 or "00:05:00"."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < 0:
            raise BoundaryCheckError(f"{name} cannot be negative")
        return float(value)
    try:
        return parse_timestamp(str(value))
    except ValueError:
        raise BoundaryCheckError(f"{name} must be seconds or HH:MM:SS, got {value!r}") from None
