"""The Python API: detect_boundaries() / run_boundary_check().

Uses the synthetic scorebar video and fake OCR engine from test_find.py
(the four sixes of the sample video, hidden by "replays" in between).
"""

import pytest

from boundary_check import BoundaryCheckError, detect_boundaries, run_boundary_check
from boundary_check.find import SCOREBOARD_FILE
from boundary_check.output import BALL_FIELDS
from test_find import FakeEngine, video  # noqa: F401  (video is a fixture)


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("default:\n  threshold: none\n  find_frames: 10\nbroadcasters: {}\n",
                    encoding="utf-8")
    return path


def test_returns_one_dict_per_ball_and_writes_nothing(video, config, tmp_path):
    balls = detect_boundaries(video, first_innings=2, config=config, engine=FakeEngine())
    assert [(b["over"], b["label"], b["innings"]) for b in balls] == [
        ("19.1", "SIX", 2), ("19.2", "SIX", 2), ("19.3", "SIX", 2), ("19.4", "SIX", 2)]
    assert list(balls[0].keys()) == BALL_FIELDS
    assert [p.name for p in tmp_path.iterdir()] == ["config.yaml"]    # no files written


def test_ball_timing(video, config):
    # The synthetic video: 137-6 shown 0-10 s, hidden 10-15 s, 143-6 from 15 s ...
    balls = detect_boundaries(video, first_innings=2, config=config, engine=FakeEngine())
    first = balls[0]
    assert first["timestamp_sec"] == 15.0          # when 143-6 first appeared
    assert first["estimated_ball_sec"] == 9.0      # last moment 137-6 was still shown
    assert first["estimated_ball_time"] == "00:00:09"
    assert first["window_start_sec"] == 0.0
    for ball in balls:
        assert ball["window_start_sec"] <= ball["estimated_ball_sec"] <= ball["timestamp_sec"]


def test_out_dir_writes_files_and_reuses_the_scoreboard(video, config, tmp_path):
    out = tmp_path / "run"
    engine = FakeEngine()
    first = run_boundary_check(video, first_innings=2, config=config, engine=engine, out_dir=out)
    assert (out / "balls.json").is_file() and (out / SCOREBOARD_FILE).is_file()
    assert "Innings 2: SIX 4" in first.summary
    assert first.run.ocr_runs > 0

    calls = engine.detect_calls
    messages = []
    run_boundary_check(video, first_innings=2, config=config, engine=engine, out_dir=out,
                       progress=messages.append)
    assert engine.detect_calls == calls                      # not searched again
    assert any("found by an earlier run" in m for m in messages)


def test_start_and_end_accept_text_or_seconds(video, config):
    by_text = detect_boundaries(video, first_innings=2, config=config, engine=FakeEngine(),
                                start="00:00:20", end="00:00:45")
    by_seconds = detect_boundaries(video, first_innings=2, config=config, engine=FakeEngine(),
                                   start=20, end=45)
    assert [b["over"] for b in by_text] == [b["over"] for b in by_seconds] == ["19.2", "19.3"]


@pytest.mark.parametrize("kwargs, message", [
    ({"video": "missing.mp4"}, "Video not found"),
    ({"start": 50, "end": 10}, "end time must be later"),
    ({"start": "half past"}, "seconds or HH:MM:SS"),
    ({"first_innings": 5}, "first_innings"),
    ({"debug": True}, "output folder"),
    ({"broadcaster": "nobody"}, "Unknown broadcaster"),
])
def test_bad_input_raises_a_clear_error(video, config, kwargs, message):
    args = {"video": video, "config": config, "engine": FakeEngine(), **kwargs}
    with pytest.raises(BoundaryCheckError, match=message):
        detect_boundaries(**args)


def test_scoreboard_not_found_raises(video, config):
    class Blind(FakeEngine):
        def detect(self, strip):
            return []
    with pytest.raises(BoundaryCheckError, match="Calibrate it by hand"):
        detect_boundaries(video, config=config, engine=Blind())
