"""Match situation: start score/overs, and target / total overs / innings from
the chase graphic. The text pieces copy what EasyOCR really returned on the
sample videos (positions in full-frame pixels)."""

import json

from boundary_check import detect_boundaries, run_boundary_check
from boundary_check.align import BallRow
from boundary_check.find import SCOREBOARD_FILE
from boundary_check.locate import FrameText, TextPiece
from boundary_check.output import SITUATION_FILE
from boundary_check.parse import Overs, Score
from boundary_check.pipeline import Reading
from boundary_check.situation import (ChaseText, chase_text, match_situation, start_state,
                                      summary_lines)
from test_api import config  # noqa: F401  (fixture)
from test_find import FakeEngine, video  # noqa: F401  (fixture)


def piece(x, y, w, h, text, conf=0.95):
    return TextPiece((x, y, w, h), text, conf)


def psl_frame(ts, runs, balls):
    """PSL 2025: "TO WIN", with RUNS and BALLS as labels and the numbers below them."""
    return FrameText(ts, (
        piece(222, 934, 194, 54, "LQv KK"), piece(481, 933, 230, 66, "120-5"),
        piece(839, 939, 56, 44, "19"),
        piece(1294, 964, 92, 32, "RUNS"), piece(1554, 964, 100, 32, "BALLS"),
        piece(1052, 988, 116, 30, "TO WIN"),
        piece(477, 1009, 92, 38, "1313"), piece(875, 1007, 96, 40, "14 12"),
        piece(1322, 1000, 32, 32, str(runs)), piece(1588, 1000, 32, 32, str(balls)),
    ))


def wt20_frame(ts, balls_piece=True):
    """WT20 2016 final: "WEST INDIES NEED 19 MORE RUNS FROM 6 BALLS" in pieces."""
    pieces = [piece(350, 673, 134, 32, "137-6 19"), piece(578, 675, 140, 26, "WEST INDIES"),
              piece(738, 675, 66, 50, "19"), piece(820, 675, 130, 26, "MORE RUNS"),
              piece(852, 699, 66, 26, "FROM"), piece(1028, 687, 74, 26, "BALLS"),
              piece(616, 701, 62, 24, "NEED")]
    if balls_piece:
        pieces.append(piece(990, 687, 30, 26, "6"))
    return FrameText(ts, tuple(pieces))


def reading(ts, score=None, overs=None, overs_text=None):
    return Reading(int(ts * 30), ts, "", 0.9, score, True, overs_text, 0.9, overs, True)


def row(over, before, after, extra=False):
    return BallRow(1, 2, over, extra, 10.0, before, after, 0, 0, "NO BOUNDARY", 0.9)


# ------------------------------------------------------------ one frame's text

def test_numbers_below_their_labels():
    chase = chase_text(psl_frame(5.0, 9, 6))
    assert (chase.runs_needed, chase.balls_left, chase.target) == (9, 6, None)


def test_number_left_of_its_label_on_the_same_line():
    chase = chase_text(wt20_frame(5.0))
    assert (chase.runs_needed, chase.balls_left) == (19, 6)


def test_missing_number_is_none_not_a_neighbour():
    # The "6" before BALLS was not read: no other number is close enough.
    assert chase_text(wt20_frame(5.0, balls_piece=False)).balls_left is None


def test_number_in_the_same_piece():
    frame = FrameText(1.0, (piece(100, 600, 400, 30, "NEED 13 RUNS FROM 8 BALLS"),))
    chase = chase_text(frame)
    assert (chase.runs_needed, chase.balls_left) == (13, 8)


def test_written_target():
    assert chase_text(FrameText(1.0, (piece(100, 600, 200, 30, "TARGET 202"),))).target == 202
    beside = FrameText(1.0, (piece(100, 600, 120, 30, "TARGET"), piece(240, 600, 60, 30, "202")))
    assert chase_text(beside).target == 202


def test_batter_card_without_chase_words_is_ignored():
    # "RUNS 45 BALLS 30" on a batter card looks like a chase panel, but nothing says chase.
    card = FrameText(1.0, (piece(100, 600, 90, 30, "RUNS"), piece(110, 640, 40, 30, "45"),
                           piece(300, 600, 100, 30, "BALLS"), piece(310, 640, 40, 30, "30")))
    assert chase_text(card) == ChaseText(1.0)


def test_far_or_misaligned_numbers_are_not_taken():
    frame = FrameText(1.0, (piece(1052, 988, 116, 30, "TO WIN"), piece(1294, 964, 92, 32, "RUNS"),
                            piece(1500, 1000, 32, 32, "9"),        # below, but not under RUNS
                            piece(1310, 1200, 32, 32, "7")))       # under RUNS, far too low
    assert chase_text(frame).runs_needed is None


# ------------------------------------------------------------- start state

def test_start_state_from_the_first_ball():
    s = start_state([row("19.1", "120-5", "120-6")], [])
    assert (s.start_runs, s.start_wickets, s.start_overs, s.start_balls) == (120, 5, 19, 0)


def test_start_state_end_of_over_and_extra():
    # The 6th ball of over 17 is shown as 17.0, so 16.5 balls were bowled before it.
    assert (start_state([row("17.0", "88-2", "89-2")], []).start_overs,
            start_state([row("17.0", "88-2", "89-2")], []).start_balls) == (16, 5)
    # A wide after 16.3 does not use a ball: 16.3 had been bowled.
    s = start_state([row("16.3+", "80-2", "81-2", extra=True)], [])
    assert (s.start_overs, s.start_balls) == (16, 3)


def test_start_state_without_balls_uses_the_first_reading():
    readings = [reading(0, None), reading(1, Score(55, 1), Overs(7, 2))]
    s = start_state([], readings)
    assert (s.start_runs, s.start_wickets, s.start_overs, s.start_balls) == (55, 1, 7, 2)
    assert start_state([], []).start_runs is None


# ------------------------------------------------------ the whole video

def psl_readings():
    # 120-5 after 19 overs, then 121-6 at 19.1 (the scoreboard every second)
    return ([reading(t, Score(120, 5), Overs(19, 0)) for t in range(0, 20)]
            + [reading(t, Score(121, 6), Overs(19, 1)) for t in range(48, 54)])


def test_target_total_overs_and_innings_from_the_chase_graphic():
    chases = [chase_text(psl_frame(5.2, 9, 6)), chase_text(psl_frame(12.0, 9, 6)),
              chase_text(psl_frame(50.1, 8, 5))]
    s = match_situation([row("19.1", "120-5", "120-6")], psl_readings(), chases)
    assert (s.target, s.total_overs, s.innings) == (129, 20, 2)
    assert "3 of 3 frames agree" in s.notes["target"]


def test_one_misread_frame_is_outvoted():
    chases = [chase_text(psl_frame(5.2, 9, 6)), chase_text(psl_frame(12.0, 9, 6)),
              chase_text(psl_frame(15.0, 3, 6))]            # "9" misread as "3"
    assert match_situation([], psl_readings(), chases).target == 129


def test_a_tie_between_different_answers_gives_nothing():
    chases = [chase_text(psl_frame(5.2, 9, 6)), chase_text(psl_frame(12.0, 3, 6))]
    s = match_situation([], psl_readings(), chases)
    assert s.target is None and s.innings is None


def test_needed_runs_without_a_score_at_that_moment_are_not_used():
    chases = [chase_text(psl_frame(30.0, 9, 6))]            # nothing readable at 29-31 s
    assert match_situation([], psl_readings(), chases).target is None


def test_total_overs_from_the_overs_text():
    readings = [reading(t, Score(14, 0), Overs(2, 4), "2.4 /20") for t in range(5)]
    s = match_situation([], readings, [])
    assert (s.total_overs, s.target, s.innings) == (20, None, None)


def test_nothing_shown_gives_only_the_start_state():
    s = match_situation([row("19.1", "137-6", "143-6")], [], [ChaseText(3.0)])
    assert (s.start_runs, s.target, s.total_overs, s.innings) == (137, None, None, None)
    assert "target not found" in summary_lines(s)[1]


# --------------------------------------------------------------------- API

def test_api_returns_and_writes_the_situation(video, config, tmp_path):
    out = tmp_path / "run"
    result = run_boundary_check(video, first_innings=2, config=config, engine=FakeEngine(),
                                out_dir=out)
    s = result.situation
    # The synthetic video starts at "137-6 19" and has no chase graphic.
    assert (s.start_runs, s.start_wickets, s.start_overs, s.start_balls) == (137, 6, 19, 0)
    assert s.target is None
    assert json.loads((out / SITUATION_FILE).read_text(encoding="utf-8"))["start_runs"] == 137
    assert "Match situation at the start of the video" in result.summary
    saved = json.loads((out / SCOREBOARD_FILE).read_text(encoding="utf-8"))
    assert len(saved["chase"]) == 10                    # one per find frame, for reuse


def test_situation_can_be_switched_off(video, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("default:\n  threshold: none\n  find_frames: 10\n  situation_frames: 0\n"
                    "broadcasters: {}\n", encoding="utf-8")
    result = run_boundary_check(video, first_innings=2, config=path, engine=FakeEngine())
    assert result.situation is None
    assert detect_boundaries(video, first_innings=2, config=path, engine=FakeEngine())


def test_reading_pairing_follows_a_wider_reading_gap():
    # Readings every 3 s: a chase frame at 4.5 s is 1.5 s from the nearest reading
    readings = [reading(t, Score(120, 5), Overs(19, 0)) for t in (0, 3, 6, 9)]
    chases = [chase_text(psl_frame(4.5, 9, 6)), chase_text(psl_frame(7.5, 9, 6))]
    s = match_situation([], readings, chases)
    assert (s.target, s.total_overs) == (129, 20)
