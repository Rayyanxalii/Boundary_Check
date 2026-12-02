"""Batter names and who faced each ball, with the text pieces EasyOCR really returned.

PSL: name and numbers are separate pieces on one line, digits sometimes stuck
together ("1314"), no star. WI: names stacked with the bowler panel next to them.
PAK: name, runs and a star in one piece ("Rizwan 1* ()"), the star sometimes read
as '"'.
"""

from boundary_check.locate import FrameText, TextPiece
from boundary_check.players import Batter, ball_players, batters_in, who_faced


def p(x, y, w, h, text, conf=0.9):
    return TextPiece((x, y, w, h), text, conf)


def frame(ts, *pieces):
    return FrameText(ts, tuple(pieces))


# ------------------------------------------------------------------- PSL

def psl(ts, left_name, left_nums, right_name, right_nums):
    return frame(ts,
                 p(60, 1000, 40, 26, "KK"),
                 p(120, 960, 200, 26, "KARACHI KINGS"),
                 p(252, 1000, 110, 26, left_name),
                 p(479, 998, 50, 26, left_nums),
                 p(654, 1000, 130, 26, right_name),
                 p(877, 996, 50, 26, right_nums),
                 p(1100, 1000, 60, 26, "TO WIN"),
                 p(1200, 1000, 60, 26, "RUNS"))


def test_psl_reads_two_batters_and_ignores_team_text():
    batters = batters_in(psl(30, "KHUsHDIL", "13 13", "AZAM KHAN", "14 12"))
    assert batters == [Batter("KHUsHDIL", "1313", False), Batter("AZAM KHAN", "1412", False)]


def test_psl_numbers_changed_finds_the_striker_even_with_stuck_digits():
    before = batters_in(psl(30, "KHUsHDIL", "13 13", "AZAM KHAN", "14 12"))
    after = batters_in(psl(37, "KHUsHDIL", "1314", "AZAM KHAN", "14 12"))
    assert who_faced(before, after, wicket=False) == ("KHUsHDIL", "numbers changed")


def test_psl_wicket_batter_who_left():
    before = batters_in(psl(40, "KHUsHDIL", "13 14", "AZAM KHAN", "14 12"))
    after = batters_in(psl(50, "ABBAS", "00", "AZAM KHAN", "14 12"))
    assert who_faced(before, after, wicket=True) == ("KHUsHDIL", "left the crease")


def test_psl_whole_video_names_are_tidied():
    frames = [psl(30, "KHUsHDIL", "13 13", "AZAM KHAN", "14 12"),
              psl(45, "KHUSHDIL", "13 14", "AZAM KHAN", "14 12"),    # after ball 0
              psl(52, "ABBAS", "00", "AZAM KHAN", "14 12"),          # after the wicket
              psl(60, "ABBAS", "41", "AZAM KHAN", "14 12")]          # after a four
    players = ball_players(frames, wickets=[False, True, False])
    assert [pl.striker for pl in players] == ["Khushdil", "Khushdil", "Abbas"]
    assert players[0].batters == ["Khushdil", "Azam Khan"]


# -------------------------------------------------------------------- WI

def wi(ts, top_nums, bottom_nums):
    return frame(ts,
                 p(213, 655, 80, 18, "SHREYAS"),
                 p(411, 655, 40, 18, top_nums),
                 p(212, 676, 110, 18, "SURYAKUMAR"),
                 p(411, 677, 40, 18, bottom_nums),
                 p(560, 655, 70, 18, "JOSEPH"),
                 p(700, 655, 90, 18, "0-0 (0.2)"),
                 p(560, 676, 60, 18, "McCOY"),
                 p(700, 676, 60, 18, "1-0 (1)"),
                 p(900, 640, 140, 16, "COMMENTATORS"),
                 p(900, 660, 300, 16, "DAREN GANGA & ROHAN GAVASKAR"),
                 p(213, 700, 90, 16, "THIS OVER"),
                 p(320, 700, 30, 16, "00"),
                 p(1000, 700, 60, 16, "135KPH"))


def test_wi_bowlers_labels_and_commentators_are_not_batters():
    assert batters_in(wi(80, "0(5)", "0 (2)")) == [Batter("SHREYAS", "0(5)", False),
                                                   Batter("SURYAKUMAR", "0(2)", False)]


def test_wi_six_goes_to_the_batter_whose_numbers_changed():
    before = batters_in(wi(80, "0(5)", "0 (2)"))
    after = batters_in(wi(95, "0(5)", "6 (3)"))
    assert who_faced(before, after, wicket=False) == ("SURYAKUMAR", "numbers changed")


def test_a_number_followed_by_a_label_is_not_a_batter():
    chase = frame(1, p(578, 676, 130, 22, "WEST INDIES"), p(738, 674, 40, 30, "19"),
                  p(790, 676, 110, 22, "MORE RUNS"))
    assert batters_in(chase) is None


# ------------------------------------------------------------------- PAK

def pak(ts, rizwan, babar):
    return frame(ts, p(300, 950, 150, 24, rizwan), p(600, 950, 70, 24, "Babar"),
                 p(690, 950, 40, 24, babar))


def test_pak_star_in_the_same_piece_marks_the_striker():
    batters = batters_in(pak(10, "Rizwan 1* ()", "1()"))
    assert batters == [Batter("Rizwan", "1()", True), Batter("Babar", "1()", False)]
    assert who_faced(batters, None, wicket=False) == ("Rizwan", "asterisk")


def test_pak_star_misread_as_quote_still_counts():
    batters = batters_in(pak(20, 'Rizwan 5" (8)', "1()"))
    assert batters[0].on_strike and batters[0].numbers == "5(8)"


def test_star_beats_the_numbers():
    before = [Batter("Babar", "1(2)", True), Batter("Rizwan", "5(8)", False)]
    after = [Batter("Babar", "1(2)", False), Batter("Rizwan", "6(9)", True)]
    assert who_faced(before, after, wicket=False) == ("Babar", "asterisk")


# ----------------------------------------------------------------- unsure

def test_no_name_when_it_cannot_be_told():
    a = [Batter("ONE", "1(1)", False), Batter("TWO", "2(2)", False)]
    assert who_faced(a, a, wicket=False) == (None, "")             # a wide: nothing changed
    assert who_faced(a, None, wicket=False) == (None, "")          # no picture after
    assert who_faced(None, a, wicket=False) == (None, "")          # no picture before
    both = [Batter("ONE", "2(2)", False), Batter("TWO", "3(3)", False)]
    assert who_faced(a, both, wicket=False) == (None, "")          # both changed: missed a ball


def test_one_batter_or_three_is_not_a_scoreboard_reading():
    one = frame(1, p(252, 1000, 110, 26, "ABBAS"), p(479, 998, 50, 26, "41"))
    assert batters_in(one) is None
    players = ball_players([one, one], wickets=[False])
    assert players[0].striker is None and players[0].batters == []


def test_missing_frames_give_no_name():
    players = ball_players([None, None], wickets=[False])
    assert players[0].striker is None


# ------------------------------------------------------- which pictures

from boundary_check.players import frame_choices  # noqa: E402


def ball(est, ts):
    return {"estimated_ball_sec": est, "timestamp_sec": ts}


def test_frame_choices_latest_visible_seconds_between_balls_first():
    balls = [ball(10, 14), ball(40, 44)]
    seen = [2, 4, 6, 8, 9.5, 15, 20, 30, 34, 36, 38, 39.5, 45, 47, 60]
    # before ball 0: up to 9, latest first, 4 s apart; before ball 1: after 14 and up to 39;
    # after the last: within 12 s of 44
    assert frame_choices(balls, seen) == [[8, 4], [38, 34, 30], [47]]


def test_frame_choices_empty_when_the_scoreboard_was_hidden():
    balls = [ball(10, 14), ball(20, 24)]
    seen = [5, 25]                 # nothing between 14 and 19: a replay
    assert frame_choices(balls, seen) == [[5], [], [25]]
    assert frame_choices([], seen) == []


def test_star_read_with_a_quote_and_a_star():
    batters = batters_in(pak(20, 'Rizwan 0"*', "0 (0)"))
    assert batters[0] == Batter("Rizwan", "0", True)


# ------------------------------------------------------ the striker's score

from boundary_check.players import runs_off_bat, score_options, striker_score  # noqa: E402


def b(raw, name="X"):
    return Batter(name, raw.replace(" ", ""), False, raw)


def test_score_options_clear_and_stuck_numbers():
    assert score_options("14 12") == [(14, 12)]
    assert score_options("0 (2)") == [(0, 2)]
    assert score_options('5" (8)') == [(5, 8)]
    assert score_options("1* (6)") == [(1, 6)]
    assert score_options("41") == [(4, 1)]                    # 4 off 1
    assert score_options("1313") == [(1, 313), (13, 13)]      # 131 off 3 is impossible
    assert score_options("102") == [(10, 2)]                  # "1 off 02" never starts with 0
    assert score_options("00") == [(0, 0)]
    assert score_options("1()") == [] and score_options("1*") == []


def test_striker_score_fits_the_ball():
    # PSL: Abbas 0 off 0 hits a four, then a six (all stuck digits)
    assert striker_score(b("00"), b("41"), 4) == (4, 1)
    assert striker_score(b("41"), b("10 2"), 6) == (10, 2)
    # WI: Suryakumar 0 (2) hits a six
    assert striker_score(b("0 (2)"), b("6 (3)"), 6) == (6, 3)


def test_striker_score_when_out():
    # PSL: Khushdil out; the picture after still shows him (the board was late): 13 off 14
    assert striker_score(b("13 13"), b("1314"), 0) == (13, 14)
    # ... or he is gone from it: his score before, plus this ball
    assert striker_score(b("13 13"), None, 0) == (13, 14)
    # Stuck digits and gone: 1 off 313 or 13 off 13 cannot be told apart
    assert striker_score(b("1313"), None, 0) is None


def test_striker_score_none_when_it_does_not_fit():
    assert striker_score(b("0 (2)"), b("0 (3)"), 1) is None   # a bye: the batter got no run
    assert striker_score(b("0 (2)"), b("0 (2)"), 0) is None   # board not updated yet
    assert striker_score(b("1()"), b("1 (2)"), 0) is None     # balls before not readable
    assert striker_score(b("0 (2)"), b("6 (3)"), None) is None


def test_runs_off_bat():
    assert runs_off_bat({"runs_delta": 4, "is_extra_delivery": False, "label": "FOUR"}) == 4
    assert runs_off_bat({"runs_delta": 7, "is_extra_delivery": True, "label": "SIX"}) == 6   # no-ball six
    assert runs_off_bat({"runs_delta": 1, "is_extra_delivery": True, "label": "NO BOUNDARY"}) is None
    assert runs_off_bat({"runs_delta": None}) is None


def test_whole_video_scores():
    # PSL as it happened: wicket (board late), four, six
    frames = [psl(30, "KHUsHDIL", "13 13", "AZAM KHAN", "14 12"),
              psl(37, "KHUSHDIL", "1314", "AZAM KHAN", "14 12"),     # board late after the wicket
              psl(55, "ABBAS", "41", "AZAM KHAN", "14 12"),
              psl(85, "ABBAS", "10 2", "AZAM KHAN", "14 12")]
    frames[2] = psl(52, "ABBAS", "00", "AZAM KHAN", "14 12")
    frames.insert(3, psl(60, "ABBAS", "41", "AZAM KHAN", "14 12"))
    del frames[1]                       # pictures before each ball, and one after the last
    players = ball_players(frames, wickets=[True, False, False], bat_runs=[0, 4, 6])
    assert [(p.striker, p.runs, p.balls) for p in players] == [
        ("Khushdil", 13, 14), ("Abbas", 4, 1), ("Abbas", 10, 2)]
    assert players[1].to_dict()["runs"] == 4
