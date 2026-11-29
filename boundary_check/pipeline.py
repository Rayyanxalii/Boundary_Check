"""Glue: video -> crops -> OCR -> parse -> stabilise -> classify -> align
(spec section 6.9).

Each frame is handled on its own; the only state carried from one second to
the next is inside the two stabilisers (and the OCR caches).
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from .align import BallRow, BallTick, align, ticks_from_change
from .classify import ScoreEvent, classify_change
from .config import Box, Broadcaster, Settings
from .locate import Layout
from .ocr import CachedOcr, OcrEngine
from .parse import Overs, Score, parse_overs, parse_score, parse_scorebar
from .preprocess import preprocess
from .roi import crop, video_boxes
from .stabilizer import make_overs_stabilizer, make_score_stabilizer
from .video import VideoInfo, probe, sample_frames


@dataclass(frozen=True)
class BoxLayout:
    """Where one layout of the scoreboard is, in this video's pixels.

    Comes from the config (hand calibration) or from automatic finding.
    """
    score_box: Box
    overs_box: Box | None = None
    overs_in_score_box: bool = False     # "137-6 19.2": overs read from the score box
    score_format: str = "runs_first"
    score_separators: str = "-/"

    @property
    def has_overs(self) -> bool:
        return self.overs_in_score_box or self.overs_box is not None


def layouts_from_broadcaster(broadcaster: Broadcaster, width: int, height: int) -> list[BoxLayout]:
    score_box, overs_box = video_boxes(broadcaster, width, height)
    return [BoxLayout(score_box, overs_box, False, broadcaster.score_format,
                      broadcaster.score_separators)]


def layouts_from_found(layouts: Sequence[Layout]) -> list[BoxLayout]:
    return [BoxLayout(lay.score_box, lay.overs_box, lay.overs_in_score_box, lay.score_format)
            for lay in layouts]


@dataclass(frozen=True)
class Reading:
    """What the scoreboard said at one sampled second."""
    frame_idx: int
    ts: float
    score_text: str
    score_conf: float
    score: Score | None          # None = not readable (hidden overlay, replay, OCR miss)
    score_ocr_ran: bool          # False = pixels unchanged, cached text reused
    overs_text: str | None       # None = no overs on this scoreboard
    overs_conf: float
    overs: Overs | None
    overs_ocr_ran: bool
    layout: int = 1              # which layout (1 = main) this reading came from


@dataclass
class _LayoutBoxes:
    layout: BoxLayout
    score_ocr: CachedOcr
    overs_ocr: CachedOcr | None


class ScoreboardReader:
    """Reads one frame's score and overs. Keeps one OCR cache per box."""

    def __init__(self, layouts: Sequence[BoxLayout], settings: Settings, engine: OcrEngine,
                 crops_dir: Path | None = None) -> None:
        if not layouts:
            raise ValueError("No scoreboard layout to read")
        prep = partial(preprocess, upscale=settings.upscale, threshold=settings.threshold,
                       target_height=settings.ocr_target_height)
        cache = partial(CachedOcr, engine, prep, change_percent=settings.crop_change_percent,
                        pixel_change=settings.crop_pixel_change,
                        refresh_seconds=settings.ocr_refresh_seconds)
        self._layouts = [_LayoutBoxes(lay, cache(), cache() if lay.overs_box else None)
                         for lay in layouts]
        self.has_overs = any(lay.has_overs for lay in layouts)
        self._crops_dir = crops_dir
        if crops_dir is not None:
            crops_dir.mkdir(parents=True, exist_ok=True)

    @property
    def caches(self) -> list[CachedOcr]:
        return [c for lb in self._layouts for c in (lb.score_ocr, lb.overs_ocr) if c is not None]

    def read(self, frame_idx: int, ts: float, frame: np.ndarray,
             previous_overs: Overs | None) -> Reading:
        """`previous_overs` is the last trusted overs value; it decides whether
        a bare '17' may be read as 17.0 (see parse.parse_overs).

        Layouts are tried in order (main first). The scoreboard shows one
        layout at a time, so another layout's box holds background or part of
        other text, which does not parse. The first layout where both score
        and overs parse wins, and the rest are not read at all, which saves
        OCR time. Failing that, the first one where the score parses.
        """
        options = []
        for n, lb in enumerate(self._layouts, start=1):
            reading = self._read_layout(n, lb, frame_idx, ts, frame, previous_overs)
            if reading.score is not None and (reading.overs is not None or not self.has_overs):
                return reading
            options.append(reading)
        for reading in options:
            if reading.score is not None:
                return reading
        return options[0]

    def _read_layout(self, n: int, lb: _LayoutBoxes, frame_idx: int, ts: float,
                     frame: np.ndarray, previous_overs: Overs | None) -> Reading:
        lay = lb.layout
        text, conf, ran = self._read_box(lb.score_ocr, lay.score_box, frame, ts, f"L{n}_score")
        if lay.overs_in_score_box:
            score, overs = parse_scorebar(text, lay.score_format, lay.score_separators,
                                          previous_overs)
            return Reading(frame_idx, ts, text, conf, score, ran, text, conf, overs, ran, n)

        score = parse_score(text, lay.score_format, lay.score_separators)
        overs_text, overs_conf, overs_ran, overs = None, 0.0, False, None
        if lb.overs_ocr is not None:
            overs_text, overs_conf, overs_ran = self._read_box(lb.overs_ocr, lay.overs_box,
                                                               frame, ts, f"L{n}_overs")
            overs = parse_overs(overs_text, previous=previous_overs)
        return Reading(frame_idx, ts, text, conf, score, ran, overs_text, overs_conf, overs,
                       overs_ran, n)

    def _read_box(self, ocr: CachedOcr, box, frame, ts, name):
        raw = crop(frame, box)
        text, conf, ran = ocr.read(raw, ts)
        # Only crops that actually went through OCR are saved, so a full match
        # gives a few thousand images, not one per second.
        if ran and self._crops_dir is not None:
            stem = self._crops_dir / f"t{ts:08.2f}_{name}"
            cv2.imwrite(f"{stem}_raw.png", raw)
            cv2.imwrite(f"{stem}.png", ocr.last_processed)
        return text, conf, ran


@dataclass
class RunResult:
    video: VideoInfo
    readings: list[Reading]      # one per sampled second
    events: list[ScoreEvent]     # one per accepted score change
    ticks: list[BallTick] | None  # one per legal ball; None when the overs are not shown
    balls: list[BallRow]         # the final per-delivery output
    ocr_runs: int                # OCR calls actually made, all boxes together
    boxes: int                   # how many boxes were read every second
    elapsed_sec: float
    ocr_refreshes: int = 0       # of those, forced by the safety refresh
    # Misread stable values that were replaced: ("score" or "overs", Correction)
    corrections: list = field(default_factory=list)


def detect(video: Path, scoreboard: Broadcaster | Sequence[BoxLayout], settings: Settings,
           engine: OcrEngine, start_sec: float | None = None, end_sec: float | None = None,
           crops_dir: Path | None = None, first_innings: int = 1,
           show_progress: bool = False) -> RunResult:
    """Run the whole module on one video.

    `scoreboard` is either a calibrated broadcaster from the config, or the
    layouts found automatically (already in this video's pixels).
    """
    started = time.perf_counter()
    info = probe(video)
    layouts = (layouts_from_broadcaster(scoreboard, info.width, info.height)
               if isinstance(scoreboard, Broadcaster) else list(scoreboard))
    reader = ScoreboardReader(layouts, settings, engine, crops_dir)
    score_stab = make_score_stabilizer(settings, first_innings)
    overs_stab = make_overs_stabilizer(settings, first_innings) if reader.has_overs else None

    readings: list[Reading] = []
    events: list[ScoreEvent] = []
    ticks: list[BallTick] = []
    # The latest readable value of each, passed to the *other* stabiliser
    # so an innings change is only accepted when the score and overs agree.
    latest_score: Score | None = None
    latest_overs: Overs | None = None
    initial_over: Overs | None = None
    initial_score: Score | None = None

    samples = sample_frames(video, settings.sample_every_seconds, start_sec, end_sec)
    if show_progress:
        samples = _with_progress(samples, _expected_samples(info, settings, start_sec, end_sec))

    for frame_idx, ts, frame in samples:
        # The stabiliser's value, not the last reading, decides whether a bare
        # "17" may mean 17.0: it has been confirmed by several readings.
        previous_overs = overs_stab.stable_value if overs_stab else None
        reading = reader.read(frame_idx, ts, frame, previous_overs)
        readings.append(reading)
        latest_score = reading.score or latest_score
        latest_overs = reading.overs or latest_overs

        change = score_stab.update(ts, reading.score, reading.score_conf, context=latest_overs)
        if change is not None:
            events.append(classify_change(change))

        if overs_stab is not None:
            change = overs_stab.update(ts, reading.overs, reading.overs_conf, context=latest_score)
            if change is not None:
                ticks.extend(ticks_from_change(change, settings.sample_every_seconds))
            if initial_over is None:
                initial_over = overs_stab.stable_value
        if initial_score is None:
            initial_score = score_stab.stable_value

    balls = align(events, ticks if overs_stab else None, settings.ball_match_tolerance_seconds,
                  initial_over, first_innings,
                  start_ts=readings[0].ts if readings else (start_sec or 0.0),
                  initial_over_ts=overs_stab.first_seen_ts if overs_stab else None,
                  initial_score=str(initial_score) if initial_score else None,
                  score_resets=[(c.ts, str(c.after)) for c in score_stab.corrections])
    return RunResult(
        video=info,
        readings=readings,
        events=events,
        ticks=ticks if overs_stab else None,
        balls=balls,
        ocr_runs=sum(c.calls - c.hits for c in reader.caches),
        boxes=len(reader.caches),
        elapsed_sec=time.perf_counter() - started,
        ocr_refreshes=sum(c.refreshes for c in reader.caches),
        corrections=[("score", c) for c in score_stab.corrections]
        + [("overs", c) for c in (overs_stab.corrections if overs_stab else [])],
    )


def _expected_samples(info: VideoInfo, settings: Settings, start_sec: float | None,
                      end_sec: float | None) -> int:
    step = max(1, round(info.fps * settings.sample_every_seconds))
    first = round(start_sec * info.fps) if start_sec else 0
    last = info.frame_count - 1
    if end_sec is not None:
        last = min(last, math.floor(end_sec * info.fps))
    return max(1, (last - first) // step + 1)


def _with_progress(samples: Iterator, total: int) -> Iterator:
    """Show progress: a tqdm bar if tqdm is installed, else a line every 10%."""
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    if tqdm is not None:
        yield from tqdm(samples, total=total, unit="s", desc="Reading scoreboard")
        return
    every = max(1, total // 10)
    for i, item in enumerate(samples, start=1):
        if i % every == 0:
            print(f"  {min(100, round(100 * i / total))}% of the video read", flush=True)
        yield item
