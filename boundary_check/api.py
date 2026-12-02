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

from .config import DEFAULT_CONFIG_PATH, ConfigError, Settings, load_config, with_settings
from .timeutil import parse_timestamp

if TYPE_CHECKING:  # only for type hints; the real imports are deferred (heavy)
    from .pipeline import RunResult
    from .situation import MatchSituation


class BoundaryCheckError(RuntimeError):
    """The run could not be done: bad input, missing OCR, unreadable video,
    or a scoreboard that could not be found. The message says what to do."""


@dataclass
class BoundaryCheckResult:
    balls: list[dict]          # one dict per delivery, the same fields as balls.json
    run: RunResult             # everything else: readings, score events, timings
    scoreboard_source: str     # how the scoreboard was located
    summary: str               # the text of summary.txt
    # Score, overs, target, total overs and innings at the start of the video
    # (None when situation_frames is 0)
    situation: MatchSituation | None = None
    # Who faced each ball, in the same order as `balls` (players.json); None when
    # read_player_names is off. A ball's "striker" is None when it could not be told.
    players: list[dict] | None = None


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
                       progress: Callable[[str], None] | None = None,
                       settings_overrides: dict | None = None) -> BoundaryCheckResult:
    """Like detect_boundaries(), but returns everything (see BoundaryCheckResult).

    `settings_overrides` changes settings for this call only, on top of the
    config file, e.g. {"sample_every_seconds": 2.0}. They are checked the same
    way as the config file (unknown names or bad values raise an error).
    """
    log = progress or (lambda message: None)
    video = Path(video)
    out = Path(out_dir) if out_dir is not None else None
    start_sec, end_sec = _seconds(start, "start"), _seconds(end, "end")

    # Check every input before loading anything heavy.
    try:
        settings_file = load_config(config or DEFAULT_CONFIG_PATH)
        if settings_overrides:
            settings_file = with_settings(settings_file, settings_overrides)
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
        chases = None
        if calibrated is not None:
            scoreboard = calibrated
            source = f"boxes calibrated by hand for broadcaster '{calibrated.name}'"
        else:
            scoreboard, source, chases = _find_or_reuse(video, out, engine, settings,
                                                        start_sec, end_sec, find_again, log)
        log(f"Reading the scoreboard in {video} every second ...")
        result = detect(video, scoreboard, settings, engine, start_sec, end_sec,
                        crops_dir=out / "crops" if debug else None,
                        first_innings=first_innings, show_progress=progress is not None)
        situation = (_read_situation(video, result, engine, settings, chases, log)
                     if settings.situation_frames > 0 else None)
        balls = [ball_to_dict(b) for b in result.balls]
        players = (_read_players(video, balls, result, engine, settings, log)
                   if settings.read_player_names and hasattr(engine, "detect") else None)
    except (VideoError, ValueError) as exc:
        raise BoundaryCheckError(f"Error: {exc}") from exc

    every = settings.sample_every_seconds
    if out is not None:
        summary = write_run_outputs(result, out, source, every, debug, situation, players)
    else:
        summary = summary_text(result, source, every, situation, players)
    return BoundaryCheckResult(balls, result, source, summary, situation, players)


def _read_players(video: Path, balls: list[dict], result: RunResult, engine, settings: Settings,
                  log: Callable[[str], None]) -> list[dict]:
    """Who faced and who bowled each ball: OCR one frame between every two balls (see players.py)."""
    from .find import strip_text
    from .locate import FrameText
    from .players import ball_players, batters_in, frame_choices
    from .video import read_frame_at

    choices = frame_choices(balls, [r.ts for r in result.readings if r.score is not None])
    log(f"Reading the batters' names: OCR on up to {sum(map(len, choices))} frames ...")
    band = settings.search_bands[0]
    frames = []
    for moments in choices:
        picked = None
        for t in moments:              # latest first; stop at the first that shows both batters
            frame = FrameText(t, strip_text(read_frame_at(video, t), band, engine))
            if batters_in(frame) is not None:
                picked = frame
                break
        frames.append(picked)
    found = ball_players(frames, [b["wickets_delta"] > 0 for b in balls], [b["over"] for b in balls])
    return [p.to_dict(ball) for p, ball in zip(found, balls)]


def _read_situation(video: Path, result: RunResult, engine, settings: Settings,
                    chases, log: Callable[[str], None]) -> MatchSituation:
    """Score, overs, target, total overs and innings at the start of the video.

    `chases` are the chase-graphic readings of the find pass (just run, or saved
    in scoreboard.json). When there are none (calibrated boxes, or an older
    scoreboard.json), `situation_frames` frames are OCR'd, chosen among the
    seconds where the score was readable, so each one can be paired with the
    score shown at that moment.
    """
    from .find import strip_text
    from .locate import FrameText
    from .situation import chase_text, match_situation
    from .video import read_frame_at

    if chases is None:
        chases = []
        if hasattr(engine, "detect"):
            with_score = [r for r in result.readings if r.score is not None]
            step = max(1, len(with_score) // settings.situation_frames)
            picks = with_score[::step][:settings.situation_frames]
            log(f"Reading the match situation: OCR on {len(picks)} frames ...")
            band = settings.search_bands[0]
            chases = [chase_text(FrameText(r.ts, strip_text(read_frame_at(video, r.ts), band, engine)))
                      for r in picks]
    return match_situation(result.balls, result.readings, chases)


def _find_or_reuse(video: Path, out: Path | None, engine, settings: Settings,
                   start_sec: float | None, end_sec: float | None, find_again: bool,
                   log: Callable[[str], None]):
    """Pass 1: find the scoreboard, or reuse what an earlier run saved in `out`.

    Returns (layouts, description of where they came from, the chase-graphic
    readings of the find pass: just made, or saved by the earlier run; None if
    an older scoreboard.json has none).
    """
    from .find import (CHECK_IMAGE, SCOREBOARD_FILE, describe, find_scoreboard, load_chase,
                       load_found, save_found, write_check_image)
    from .pipeline import layouts_from_found
    from .situation import chase_text

    if not hasattr(engine, "detect"):
        raise BoundaryCheckError("Finding the scoreboard automatically needs EasyOCR "
                                 "(ocr_engine: easyocr). Use it, or calibrate by hand and "
                                 "pass a broadcaster.")

    layouts = load_found(video, out) if out is not None and not find_again else None
    chases = None
    if layouts:
        chases = load_chase(video, out)
        log(f"Using the scoreboard found by an earlier run ({out / SCOREBOARD_FILE}). "
            "Add --find-again (or find_again=True) to search again.")
    else:
        found = find_scoreboard(video, engine, settings, start_sec, end_sec, progress=log)
        if not found.located.found:
            raise BoundaryCheckError(
                f"Could not find the scoreboard automatically. {found.located.message}\n"
                "Calibrate it by hand with tools/calibrate_roi.py and pass --broadcaster.")
        layouts = found.located.layouts
        chases = [chase_text(frame) for frame in found.frames]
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
    return layouts_from_found(layouts), source, chases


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
