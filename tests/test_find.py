"""Pass 1 (finding the scoreboard) and the automatic `run`, with fake OCR.

The synthetic video has a scorebar box in the bottom strip painted a flat grey
level that stands for a text ("137-6 19" ...). The fake engine can both
detect text in a strip (for finding) and read a box (for following).
"""

import csv
import json
import os

import cv2
import numpy as np
import pytest

import boundary_check.ocr as ocr_module
from boundary_check.__main__ import main
from boundary_check.config import Settings
from boundary_check.find import (CHECK_IMAGE, SCOREBOARD_FILE, batches, find_scoreboard, load_found,
                                 sample_times, save_found, strip_text, write_check_image)
from boundary_check.locate import Layout

W, H = 160, 90
BOX = (20, 68, 70, 16)                       # inside the bottom 30% strip (rows 63-90)
STRIP_TOP = round(H * 0.7)
# A light background: the found box includes a margin of it, and a mostly dark
# crop would be inverted by preprocessing, which changes the grey levels.
BACKGROUND = 200
TEXTS = {"137-6 19": 130, "143-6 19.1": 140, "149-6 19.2": 150, "155-6 19.3": 160, "161-6 19.4": 170}
TEXT_BY_LEVEL = {level: text for text, level in TEXTS.items()}
TIMELINE = [(0, 10, "137-6 19"), (10, 15, None), (15, 25, "143-6 19.1"), (25, 35, "149-6 19.2"),
            (35, 40, None), (40, 50, "155-6 19.3"), (50, 55, None), (55, 60, "161-6 19.4")]


def level_text(region):
    """The text a flat grey region stands for, or None for anything else."""
    h, w = region.shape[:2]
    centre = region[h * 3 // 10:h * 7 // 10, w * 3 // 10:w * 7 // 10].astype(float)
    if centre.std() > 8:
        return None
    level = min(TEXT_BY_LEVEL, key=lambda lv: abs(lv - centre.mean()))
    return TEXT_BY_LEVEL[level] if abs(level - centre.mean()) <= 5 else None


class FakeEngine:
    """detect(): finds the scorebar (and two distractors) in the bottom strip.
    read(): reads a crop by its grey level."""

    def __init__(self):
        self.detect_calls = 0

    def detect(self, strip):
        self.detect_calls += 1
        scale = strip.shape[0] / (H - STRIP_TOP)
        x, y, w, h = (round(v * scale) for v in (BOX[0], BOX[1] - STRIP_TOP, BOX[2], BOX[3]))
        found = [((round(100 * scale), 2, round(50 * scale), round(10 * scale)), "WEST INDIES", 0.99),
                 ((round(130 * scale), 2, round(10 * scale), round(10 * scale)), "19", 0.9)]
        text = level_text(strip[y:y + h, x:x + w])
        if text:
            found.append(((x, y, w, h), text, 0.9))
        return found

    def read(self, img):
        text = level_text(img)
        return (text, 0.9) if text else ("", 0.0)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("find") / "match.avi"
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (W, H))
    for n in range(5 * 60):
        t = n / 5
        frame = np.full((H, W, 3), BACKGROUND, np.uint8)
        for start, end, text in TIMELINE:
            if start <= t < end:
                x, y, w, h = BOX
                frame[y:y + h, x:x + w] = (rng.integers(0, 255, (h, w, 3), np.uint8)
                                           if text is None else TEXTS[text])
        writer.write(frame)
    writer.release()
    return path


SETTINGS = Settings(threshold="none", find_frames=10)


# ------------------------------------------------------------------- pieces

def test_sample_times_spread_over_the_video():
    assert sample_times(100, 4) == [12.5, 37.5, 62.5, 87.5]
    assert sample_times(100, 2, start=20, end=60) == [30.0, 50.0]
    assert sample_times(100, 2, end=500) == [25.0, 75.0]      # end past the video


def test_strip_text_returns_full_frame_boxes():
    class OnePiece:
        def detect(self, img):
            self.shape = img.shape
            return [((80, 40, 160, 32), "145-3", 0.9)]
    detector = OnePiece()
    frame = np.zeros((360, 640, 3), np.uint8)                  # small video: enlarged x2
    pieces = strip_text(frame, (0.7, 1.0), detector)
    assert detector.shape[0] == (360 - 252) * 2
    assert pieces[0].box == (40, 252 + 20, 80, 16)


# -------------------------------------------------------------- the find pass

def test_find_scoreboard(video):
    found = find_scoreboard(video, FakeEngine(), SETTINGS, progress=lambda *_: None)
    assert found.located.found
    assert found.band == (0.7, 1.0)
    layout = found.located.layouts[0]
    assert layout.overs_in_score_box
    x, y, w, h = layout.score_box
    assert x <= 20 and y <= 68 and x + w >= 90 and y + h >= 84   # covers the whole box


def test_second_strip_is_searched_only_if_the_first_finds_nothing(video):
    class TopOnly:
        """Nothing in the bottom strip (first 10 calls); a scoreboard in the top one."""
        def __init__(self):
            self.detect_calls = 0

        def detect(self, strip):
            self.detect_calls += 1
            if self.detect_calls <= 10:
                return []
            return [((40, 20, 160, 40), f"{100 + self.detect_calls}-2 {self.detect_calls}.1", 0.9)]
    # The top strip is only searched when the config asks for it
    two_strips = Settings(threshold="none", find_frames=10, search_bands=((0.7, 1.0), (0.0, 0.3)))
    engine = TopOnly()
    found = find_scoreboard(video, engine, two_strips, progress=lambda *_: None)
    assert engine.detect_calls == 20                 # 10 frames x 2 strips
    assert found.band == (0.0, 0.3)
    assert found.located.layouts[0].score_box[1] < H * 0.3


def test_default_searches_only_the_bottom_strip(video):
    class Blind:
        def __init__(self):
            self.detect_calls = 0

        def detect(self, strip):
            self.detect_calls += 1
            return []
    engine = Blind()
    found = find_scoreboard(video, engine, SETTINGS, progress=lambda *_: None)
    assert engine.detect_calls == 10                 # 10 frames, bottom strip only
    assert not found.located.found


# ------------------------------------------------- batches (find_batch_frames)

class Counting:
    """Finds a score that goes up with every call, after `blind_calls` calls that find nothing."""
    def __init__(self, blind_calls=0):
        self.detect_calls = 0
        self.blind_calls = blind_calls

    def detect(self, strip):
        self.detect_calls += 1
        if self.detect_calls <= self.blind_calls:
            return []
        n = self.detect_calls
        return [((40, 2, 160, 10), f"{100 + n}-2 {n // 6}.{n % 6}", 0.9)]


def test_batches_are_spread_and_cover_every_time():
    times = sample_times(100, 40)
    parts = batches(times, 10)
    assert len(parts) == 4 and all(len(p) == 10 for p in parts)
    assert sorted(t for p in parts for t in p) == times              # nothing left out, nothing twice
    for p in parts:                                                  # each batch spans the whole video
        assert p[0] < 10 and p[-1] > 90
    assert parts[0][0] < parts[1][0] < parts[0][1]                   # batch 2 fills batch 1's gaps
    assert batches(times, 0) == [times] and batches(times, 40) == [times]


def test_stops_after_the_first_batch_when_found(video):
    engine = Counting()
    found = find_scoreboard(video, engine, Settings(threshold="none", find_frames=40),
                            progress=lambda *_: None)
    assert found.located.found
    assert engine.detect_calls == 10                 # 1 batch of 10, not all 40
    assert len(found.frames) == 10


def test_looks_at_the_next_batch_when_not_found_yet(video):
    engine = Counting(blind_calls=10)                # the whole first batch sees nothing
    found = find_scoreboard(video, engine, Settings(threshold="none", find_frames=40),
                            progress=lambda *_: None)
    assert found.located.found
    assert engine.detect_calls == 20                 # batch 2 found it
    assert [f.ts for f in found.frames] == sorted(f.ts for f in found.frames)


def test_one_or_two_sightings_are_not_enough(video):
    class TwiceOnly:
        """The score is readable in only 2 of all 40 frames: never the 3 sightings needed."""
        def __init__(self):
            self.detect_calls = 0

        def detect(self, strip):
            self.detect_calls += 1
            if self.detect_calls in (1, 11):         # first frame of batches 1 and 2
                return [((40, 2, 160, 10), f"{100 + self.detect_calls}-2 19.{self.detect_calls % 6}", 0.9)]
            return []
    engine = TwiceOnly()
    found = find_scoreboard(video, engine, Settings(threshold="none", find_frames=40),
                            progress=lambda *_: None)
    assert not found.located.found                   # one picture could be a bowler's figures
    assert engine.detect_calls == 40                 # so it kept looking, up to the limit


def test_never_more_than_find_frames(video):
    engine = Counting(blind_calls=1000)
    found = find_scoreboard(video, engine, Settings(threshold="none", find_frames=40),
                            progress=lambda *_: None)
    assert not found.located.found
    assert engine.detect_calls == 40                 # same limit as before the batches


def test_batch_size_zero_looks_at_all_frames_at_once(video):
    engine = Counting()
    find_scoreboard(video, engine, Settings(threshold="none", find_frames=40, find_batch_frames=0),
                    progress=lambda *_: None)
    assert engine.detect_calls == 40


def test_nothing_found(video):
    class Blind:
        def detect(self, strip):
            return [((0, 0, 50, 10), "WEST INDIES", 0.99)]
    found = find_scoreboard(video, Blind(), SETTINGS, progress=lambda *_: None)
    assert not found.located.found and found.band is None
    assert "No score-like text" in found.located.message


# ---------------------------------------------------------- saving and reusing

def test_saved_result_is_reused_only_for_the_same_video(video, tmp_path):
    found = find_scoreboard(video, FakeEngine(), SETTINGS, progress=lambda *_: None)
    save_found(found, video, tmp_path)
    assert load_found(video, tmp_path) == found.located.layouts

    stat = video.stat()
    os.utime(video, (stat.st_atime, stat.st_mtime + 10))      # "edited" video
    try:
        assert load_found(video, tmp_path) is None
    finally:
        os.utime(video, (stat.st_atime, stat.st_mtime))


def test_broken_saved_file_means_search_again(video, tmp_path):
    (tmp_path / SCOREBOARD_FILE).write_text("{not json", encoding="utf-8")
    assert load_found(video, tmp_path) is None


def test_check_image(video, tmp_path):
    layout = Layout((16, 64, 78, 24), None, True, "runs_first", 8, 1.0, ("137-6 19",), 20.0)
    path = write_check_image(video, [layout], tmp_path)
    image = cv2.imread(str(path))
    assert image.shape == (H, W, 3)
    assert tuple(image[64, 40]) != (BACKGROUND,) * 3         # the box outline was drawn


# ------------------------------------------------- `run` with no --broadcaster

def test_run_finds_the_scoreboard_then_reuses_it(video, tmp_path, monkeypatch, capsys):
    engine = FakeEngine()
    monkeypatch.setattr(ocr_module, "make_engine", lambda settings: engine)
    config = tmp_path / "config.yaml"
    # read_player_names off: only count the scoreboard search's OCR
    config.write_text("default:\n  threshold: none\n  find_frames: 10\n"
                      "  read_player_names: false\nbroadcasters: {}\n", encoding="utf-8")
    out = tmp_path / "out"
    args = ["run", "--video", str(video), "--out", str(out), "--config", str(config),
            "--first-innings", "2"]

    assert main(args) == 0
    assert engine.detect_calls == 10
    assert (out / SCOREBOARD_FILE).is_file() and (out / CHECK_IMAGE).is_file()
    with (out / "balls.csv").open(newline="", encoding="utf-8") as f:
        balls = list(csv.DictReader(f))
    assert [(b["over"], b["label"]) for b in balls] == [
        ("19.1", "SIX"), ("19.2", "SIX"), ("19.3", "SIX"), ("19.4", "SIX")]
    assert "found automatically" in (out / "summary.txt").read_text(encoding="utf-8")
    saved = json.loads((out / SCOREBOARD_FILE).read_text(encoding="utf-8"))
    assert saved["layouts"][0]["overs_in_score_box"] is True

    capsys.readouterr()
    assert main(args) == 0                                   # second run: no searching
    assert engine.detect_calls == 10
    assert "found by an earlier run" in capsys.readouterr().out

    assert main(args + ["--find-again"]) == 0
    assert engine.detect_calls == 20


def test_run_without_scoreboard_explains_what_to_do(video, tmp_path, monkeypatch, capsys):
    class Blind(FakeEngine):
        def detect(self, strip):
            return []
    monkeypatch.setattr(ocr_module, "make_engine", lambda settings: Blind())
    config = tmp_path / "config.yaml"
    config.write_text("default:\n  find_frames: 10\n", encoding="utf-8")
    code = main(["run", "--video", str(video), "--out", str(tmp_path / "out"), "--config", str(config)])
    assert code == 1
    assert "calibrate it by hand" in capsys.readouterr().err.lower()
