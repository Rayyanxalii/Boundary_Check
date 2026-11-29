"""The whole pipeline on synthetic videos, with fake OCR engines.

Real OCR is not needed: the fake engines return known text, so these tests
check everything around the OCR (sampling, cropping, caching, stabilising,
classifying, aligning and writing the outputs).
"""

import csv
import json

import cv2
import numpy as np
import pytest

from boundary_check.classify import NO_BOUNDARY, SIX
from boundary_check.config import Broadcaster, Settings
from boundary_check.output import BALL_FIELDS, READINGS_COLUMNS, write_run_outputs
from boundary_check.parse import Overs, Score
from boundary_check.pipeline import BoxLayout, detect
from boundary_check.preprocess import PAD_PX

SIZE = (160, 90)                      # width, height
SCORE_BOX = (10, 10, 40, 20)
OVERS_BOX = (60, 10, 30, 20)


def broadcaster(overs_box=OVERS_BOX):
    return Broadcaster("test", SIZE, SCORE_BOX, overs_box)


def write_video(path, fps, seconds, paint):
    """paint(frame, t) draws the boxes for time t (in seconds)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, SIZE)
    for n in range(fps * seconds):
        frame = np.full((SIZE[1], SIZE[0], 3), 30, np.uint8)
        paint(frame, n / fps)
        writer.write(frame)
    writer.release()
    return path


def fill(frame, box, level):
    x, y, w, h = box
    frame[y:y + h, x:x + w] = level


# ------------------------------------------------- scripted engine: cache tests

class ScriptedEngine:
    """Returns the next text from a script each time OCR actually runs."""

    def __init__(self, script):
        self.script = list(script)

    def read(self, img):
        return self.script.pop(0), 0.8


@pytest.fixture(scope="module")
def two_state_video(tmp_path_factory):
    # Both boxes change once, at t = 2.5 s
    def paint(frame, t):
        level = 60 if t < 2.5 else 200
        fill(frame, SCORE_BOX, level)
        fill(frame, OVERS_BOX, level)
    return write_video(tmp_path_factory.mktemp("v") / "two.avi", 10, 5, paint)


def test_ocr_runs_only_when_the_crop_changes(two_state_video, tmp_path):
    # Call order per frame is score then overs; OCR runs at t=0 and t=3 only.
    engine = ScriptedEngine(["137-6", "19", "143-6", "19.1"])
    result = detect(two_state_video, broadcaster(), Settings(), engine, crops_dir=tmp_path / "crops")

    readings = result.readings
    assert [r.ts for r in readings] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert [r.score for r in readings] == [Score(137, 6)] * 3 + [Score(143, 6)] * 2
    assert [r.overs for r in readings] == [Overs(19, 0)] * 3 + [Overs(19, 1)] * 2
    assert [r.score_ocr_ran for r in readings] == [True, False, False, True, False]
    assert engine.script == []                       # exactly 4 OCR calls
    assert (result.ocr_runs, result.boxes) == (4, 2)

    # Debug crops are saved only for the seconds where OCR ran
    names = sorted(p.name for p in (tmp_path / "crops").iterdir())
    assert names == ["t00000.00_L1_overs.png", "t00000.00_L1_overs_raw.png",
                     "t00000.00_L1_score.png", "t00000.00_L1_score_raw.png",
                     "t00003.00_L1_overs.png", "t00003.00_L1_overs_raw.png",
                     "t00003.00_L1_score.png", "t00003.00_L1_score_raw.png"]


def test_unparseable_text_becomes_none(two_state_video):
    engine = ScriptedEngine(["6 19.2", "", "143-6", "19.1"])
    result = detect(two_state_video, broadcaster(), Settings(), engine)
    assert result.readings[0].score is None and result.readings[0].score_text == "6 19.2"
    assert result.readings[0].overs is None
    assert result.readings[3].score == Score(143, 6)


def test_start_and_end_limit_the_readings(two_state_video):
    engine = ScriptedEngine(["143-6", "19.1"])
    result = detect(two_state_video, broadcaster(), Settings(), engine, start_sec=3.0, end_sec=4.0)
    assert [r.ts for r in result.readings] == [3.0, 4.0]


# ------------------------------------------- level engine: end-to-end scenario
#
# Each box is painted a flat grey level, and LevelEngine turns the level back
# into text. Score and overs use separate level ranges so one table serves both.

SCORE_LEVELS = {"137-6": 130, "143-6": 140, "149-6": 150, "155-6": 160, "161-6": 170}
OVERS_LEVELS = {"19": 190, "19.1": 200, "19.2": 210, "19.3": 220, "19.4": 230}
TEXT_BY_LEVEL = {v: k for k, v in {**SCORE_LEVELS, **OVERS_LEVELS}.items()}


class LevelEngine:
    def __init__(self, text_by_level=None):
        self.table = text_by_level or TEXT_BY_LEVEL

    def read(self, img):
        core = img[PAD_PX + 5:-PAD_PX - 5, PAD_PX + 5:-PAD_PX - 5].astype(float)
        if core.std() > 8:            # noisy pattern = replay, nothing to read
            return "", 0.0
        level = min(self.table, key=lambda lv: abs(lv - core.mean()))
        return self.table[level], 0.9


# The last over of the WT20 2016 final, as in the sample video: the overlay is
# hidden during the replay after each six.
FOUR_SIXES = [  # (from second, to second, score text or None for hidden, overs text)
    (0, 10, "137-6", "19"), (10, 15, None, None),
    (15, 25, "143-6", "19.1"), (25, 35, "149-6", "19.2"), (35, 40, None, None),
    (40, 50, "155-6", "19.3"), (50, 55, None, None), (55, 60, "161-6", "19.4"),
]


@pytest.fixture(scope="module")
def four_sixes_video(tmp_path_factory):
    rng = np.random.default_rng(0)

    def paint(frame, t):
        for start, end, score, overs in FOUR_SIXES:
            if start <= t < end:
                if score is None:     # replay: busy picture where the boxes were
                    for box in (SCORE_BOX, OVERS_BOX):
                        x, y, w, h = box
                        frame[y:y + h, x:x + w] = rng.integers(0, 255, (h, w, 3), np.uint8)
                else:
                    fill(frame, SCORE_BOX, SCORE_LEVELS[score])
                    fill(frame, OVERS_BOX, OVERS_LEVELS[overs])
    return write_video(tmp_path_factory.mktemp("v") / "four_sixes.avi", 5, 60, paint)


SETTINGS = Settings(threshold="none")   # keep the grey levels for LevelEngine


def test_four_sixes_end_to_end(four_sixes_video):
    result = detect(four_sixes_video, broadcaster(), SETTINGS, LevelEngine(), first_innings=2)

    assert [(b.over, b.label, b.innings, b.is_extra_delivery) for b in result.balls] == [
        ("19.1", SIX, 2, False), ("19.2", SIX, 2, False),
        ("19.3", SIX, 2, False), ("19.4", SIX, 2, False)]
    assert [(b.score_before, b.score_after) for b in result.balls] == [
        ("137-6", "143-6"), ("143-6", "149-6"), ("149-6", "155-6"), ("155-6", "161-6")]
    assert [b.ball_id for b in result.balls] == [1, 2, 3, 4]
    # Timestamps: when each new over value was first seen
    assert [b.timestamp_sec for b in result.balls] == [15.0, 25.0, 40.0, 55.0]
    assert len(result.events) == 4 and len(result.ticks) == 4


def test_score_and_overs_in_one_box(tmp_path):
    # Like the sample video: one box shows "137-6 19", "143-6 19.1", ...
    combined = {"137-6 19": 130, "143-6 19.1": 140, "149-6 19.2": 150, "155-6 19.3": 160,
                "161-6 19.4": 170}
    timeline = [(0, 10, "137-6 19"), (10, 15, None), (15, 25, "143-6 19.1"), (25, 35, "149-6 19.2"),
                (35, 40, None), (40, 50, "155-6 19.3"), (50, 55, None), (55, 60, "161-6 19.4")]
    rng = np.random.default_rng(1)

    def paint(frame, t):
        for start, end, text in timeline:
            if start <= t < end:
                x, y, w, h = SCORE_BOX
                frame[y:y + h, x:x + w] = (rng.integers(0, 255, (h, w, 3), np.uint8) if text is None
                                           else combined[text])
    video = write_video(tmp_path / "combined.avi", 5, 60, paint)

    engine = LevelEngine({level: text for text, level in combined.items()})
    layout = BoxLayout(SCORE_BOX, overs_in_score_box=True)
    result = detect(video, [layout], SETTINGS, engine, first_innings=2)
    assert result.boxes == 1
    assert [(b.over, b.label) for b in result.balls] == [
        ("19.1", SIX), ("19.2", SIX), ("19.3", SIX), ("19.4", SIX)]


def test_two_layouts_are_both_read(tmp_path):
    # The score moves between two places (like layouts A and B); whichever box
    # holds it is read, the other only shows a flat background.
    layout_b_box = (60, 40, 40, 20)
    timeline = [(0, 10, "A", "137-6", "19"), (10, 20, "B", "143-6", "19.1"),
                (20, 30, "A", "149-6", "19.2"), (30, 40, "B", "155-6", "19.3")]

    def paint(frame, t):
        for start, end, where, score, overs in timeline:
            if start <= t < end:
                score_box, overs_box = (SCORE_BOX, OVERS_BOX) if where == "A" else \
                    (layout_b_box, (110, 40, 30, 20))
                fill(frame, score_box, SCORE_LEVELS[score])
                fill(frame, overs_box, OVERS_LEVELS[overs])
    video = write_video(tmp_path / "two_layouts.avi", 5, 40, paint)

    layouts = [BoxLayout(SCORE_BOX, OVERS_BOX), BoxLayout(layout_b_box, (110, 40, 30, 20))]
    result = detect(video, layouts, SETTINGS, LevelEngine())
    assert [(b.over, b.label) for b in result.balls] == [("19.1", SIX), ("19.2", SIX), ("19.3", SIX)]
    assert {r.layout for r in result.readings} == {1, 2}


def test_no_overs_box_lists_score_changes_only(four_sixes_video):
    result = detect(four_sixes_video, broadcaster(overs_box=None), SETTINGS, LevelEngine())
    assert result.ticks is None
    assert [(b.over, b.label) for b in result.balls] == [("", SIX)] * 4


def test_unreadable_end_of_over_is_inferred(tmp_path):
    # Like WI vs IND: at the end of the over the overs box shows something
    # OCR cannot read (noise here) while the score goes up by 6, then "19.1".
    rng = np.random.default_rng(2)
    levels = {"18.5": 230, "19.1": 200}                 # reuse two overs levels
    table = {**TEXT_BY_LEVEL, 230: "18.5", 200: "19.1"}
    timeline = [(0, 10, "137-6", "18.5"), (10, 20, "143-6", None), (20, 30, "143-6", "19.1")]

    def paint(frame, t):
        for start, end, score, overs in timeline:
            if start <= t < end:
                fill(frame, SCORE_BOX, SCORE_LEVELS[score])
                x, y, w, h = OVERS_BOX
                frame[y:y + h, x:x + w] = (rng.integers(0, 255, (h, w, 3), np.uint8) if overs is None
                                           else levels[overs])
    video = write_video(tmp_path / "over_end.avi", 5, 30, paint)

    result = detect(video, broadcaster(), SETTINGS, LevelEngine(table))
    assert [(b.over, b.label, b.flags) for b in result.balls] == [
        ("19.0", SIX, ["inferred_ball"]), ("19.1", NO_BOUNDARY, [])]


def test_dot_balls_appear_as_no_boundary(tmp_path):
    # Overs move on, score stays: two dot balls
    timeline = [(0, 10, "137-6", "19"), (10, 20, "137-6", "19.1"), (20, 30, "137-6", "19.2")]

    def paint(frame, t):
        for start, end, score, overs in timeline:
            if start <= t < end:
                fill(frame, SCORE_BOX, SCORE_LEVELS[score])
                fill(frame, OVERS_BOX, OVERS_LEVELS[overs])
    video = write_video(tmp_path / "dots.avi", 5, 30, paint)

    result = detect(video, broadcaster(), SETTINGS, LevelEngine())
    assert [(b.over, b.label, b.runs_delta) for b in result.balls] == [
        ("19.1", NO_BOUNDARY, 0), ("19.2", NO_BOUNDARY, 0)]


# -------------------------------------------------------------------- outputs

def test_output_files(four_sixes_video, tmp_path):
    result = detect(four_sixes_video, broadcaster(), SETTINGS, LevelEngine(), first_innings=2)
    summary = write_run_outputs(result, tmp_path, "test", 1.0, debug=True)

    records = json.loads((tmp_path / "balls.json").read_text(encoding="utf-8"))
    assert list(records[0].keys()) == BALL_FIELDS
    # 137-6 is on screen until 9 s, hidden (replay) 10-15 s, 143-6 from 15 s:
    # shown at 15 s, best guess 9 s, and it can't be before the start (0 s).
    assert records[0] | {"confidence": None} == {
        "ball_id": 1, "innings": 2, "over": "19.1", "is_extra_delivery": False,
        "timestamp_sec": 15.0, "timestamp": "00:00:15",
        "estimated_ball_sec": 9.0, "estimated_ball_time": "00:00:09", "window_start_sec": 0.0,
        "score_before": "137-6", "score_after": "143-6", "runs_delta": 6, "wickets_delta": 0,
        "label": "SIX", "confidence": None, "flags": [], "notes": ""}
    # Each later ball's window starts when the previous result appeared
    assert [r["window_start_sec"] for r in records] == [0.0, 15.0, 25.0, 40.0]
    assert [r["estimated_ball_sec"] for r in records] == [9.0, 24.0, 34.0, 49.0]

    with (tmp_path / "balls.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["label"] for r in rows] == ["SIX"] * 4
    assert rows[0]["is_extra_delivery"] == "0" and rows[0]["flags"] == ""

    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 4
    with (tmp_path / "readings.csv").open(newline="", encoding="utf-8") as f:
        readings = list(csv.DictReader(f))
    assert list(readings[0].keys()) == READINGS_COLUMNS and len(readings) == 60

    assert "Innings 2: SIX 4, FOUR 0, rows 4 (4 legal balls, 0 extras)" in summary
    assert (tmp_path / "summary.txt").read_text(encoding="utf-8") == summary


def test_readings_csv_only_with_debug(four_sixes_video, tmp_path):
    result = detect(four_sixes_video, broadcaster(), SETTINGS, LevelEngine())
    write_run_outputs(result, tmp_path, "test", 1.0, debug=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "balls.csv", "balls.json", "events.csv", "summary.txt"]
