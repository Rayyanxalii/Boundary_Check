from boundary_check.align import BallTick, align
from boundary_check.classify import FOUR, NO_BOUNDARY, SIX, classify_delta, ScoreEvent
from boundary_check.parse import Overs, Score

TOLERANCE = 10


def event(ts, before, after, innings=1, confidence=0.9):
    runs = after[0] - before[0]
    wickets = after[1] - before[1]
    label, flags = classify_delta(runs, wickets)
    return ScoreEvent(ts=ts, innings=innings, before=Score(*before), after=Score(*after),
                      runs_delta=runs, wickets_delta=wickets, label=label,
                      confidence=confidence, flags=flags)


def tick(ts, over, ball, innings=1):
    return BallTick(ts=ts, innings=innings, over=Overs(over, ball))


def test_four_attaches_to_tick_two_seconds_later():
    rows = align([event(100, (140, 3), (144, 3))], [tick(102, 16, 4)], TOLERANCE)
    assert len(rows) == 1
    row = rows[0]
    assert (row.over, row.label, row.is_extra_delivery) == ("16.4", FOUR, False)
    assert (row.score_before, row.score_after, row.runs_delta) == ("140-3", "144-3", 4)
    assert row.timestamp_sec == 102


def test_no_ball_six_without_tick_becomes_extra_row():
    ticks = [tick(70, 16, 3), tick(130, 16, 4)]
    rows = align([event(100, (140, 3), (147, 3))], ticks, TOLERANCE)
    assert [r.over for r in rows] == ["16.3", "16.3+", "16.4"]
    extra = rows[1]
    assert extra.is_extra_delivery and extra.label == SIX
    assert [r.ball_id for r in rows] == [1, 2, 3]


def test_dot_ball_tick_is_no_boundary():
    rows = align([], [tick(50, 2, 1)], TOLERANCE)
    assert len(rows) == 1
    assert rows[0].label == NO_BOUNDARY
    assert rows[0].runs_delta == 0 and rows[0].confidence == 1.0


def test_two_events_on_one_tick_are_merged():
    events = [event(100, (140, 3), (141, 3)), event(103, (141, 3), (145, 3))]
    rows = align(events, [tick(101, 16, 4)], TOLERANCE)
    assert len(rows) == 1
    row = rows[0]
    assert row.label == FOUR                       # stronger label wins
    assert "merged_events" in row.flags
    assert row.score_before == "140-3" and row.score_after == "145-3"
    assert row.runs_delta == 5
    assert "140-3->141-3" in row.notes and "141-3->145-3" in row.notes


def test_extra_before_first_tick_uses_initial_over():
    rows = align([event(5, (20, 0), (21, 0))], [tick(40, 3, 2)], TOLERANCE,
                 initial_over=Overs(3, 1))
    assert rows[0].over == "3.1+"


def test_events_do_not_match_ticks_from_another_innings():
    # Last ball of innings 1 at t=100; a four in innings 2 only 5 s later
    # (within tolerance) must still not be attached to it.
    rows = align([event(105, (0, 0), (4, 0), innings=2)], [tick(100, 19, 5, innings=1)], TOLERANCE)
    assert [(r.over, r.innings) for r in rows] == [("19.5", 1), ("0.0+", 2)]


def test_over_starting_on_bare_19_gives_four_sixes_on_the_right_balls():
    """Mirrors sample video 4_ball_six.mp4: the overs show a bare '19' at the
    start, then four sixes. Runs parse -> stabilise -> classify -> align on
    the text the OCR would return each second (None = overlay hidden)."""
    from boundary_check.align import tick_from_change
    from boundary_check.classify import classify_change
    from boundary_check.parse import parse_overs, parse_score
    from boundary_check.stabilizer import Stabilizer, overs_validator, score_validator

    timeline = ([("137-6", "19")] * 18 + [(None, None)] * 12          # replay of the 1st six
                + [("143-6", "19.1")] * 8 + [("149-6", "19.2")] * 20
                + [(None, None)] * 10 + [("155-6", "19.3")] * 30
                + [(None, None)] * 10 + [("161-6", "19.4")] * 6)

    score = Stabilizer(score_validator(7), 2, 60)
    overs = Stabilizer(overs_validator(), 2, 60)
    events, ticks = [], []
    last_score = last_overs = None
    for ts, (score_text, overs_text) in enumerate(timeline):
        s = parse_score(score_text)
        o = parse_overs(overs_text, previous=overs.stable_value)
        last_score, last_overs = s or last_score, o or last_overs
        if (c := score.update(ts, s, context=last_overs)) is not None:
            events.append(classify_change(c))
        if (c := overs.update(ts, o, context=last_score)) is not None:
            ticks.append(tick_from_change(c))

    rows = align(events, ticks, TOLERANCE)
    assert [(r.over, r.label, r.is_extra_delivery) for r in rows] == [
        ("19.1", SIX, False), ("19.2", SIX, False), ("19.3", SIX, False), ("19.4", SIX, False)]


def test_inferred_end_of_over_ball_gets_its_own_row():
    from boundary_check.align import ticks_from_change
    from boundary_check.stabilizer import Change

    # 1.5 last seen at 100 s; the over's last ball (a SIX, score shown at
    # 101 s) never had its "2" read; 2.1 was read at 160 s.
    change = Change(ts=160, before=Overs(1, 5), after=Overs(2, 1), innings=1,
                    confidence=0.9, flags=("inferred_ball",), before_last_seen=100)
    ticks = ticks_from_change(change)
    assert [(str(t.over), t.ts, t.flags) for t in ticks] == [
        ("2.0", 101, ("inferred_ball",)), ("2.1", 160, ())]

    rows = align([event(101, (11, 1), (17, 1))], ticks, TOLERANCE)
    assert [(r.over, r.label, r.is_extra_delivery, r.flags) for r in rows] == [
        ("2.0", SIX, False, ["inferred_ball"]), ("2.1", NO_BOUNDARY, False, [])]


def test_several_missed_balls_are_all_added():
    from boundary_check.align import ticks_from_change
    from boundary_check.stabilizer import Change

    # WI vs IND: 0.5 last seen at 255 s, overs unreadable, 1.2 read at 356 s
    change = Change(ts=356, before=Overs(0, 5), after=Overs(1, 2), innings=1, confidence=0.9,
                    flags=("gap", "inferred_ball"), before_last_seen=255)
    ticks = ticks_from_change(change)
    assert [(str(t.over), t.flags) for t in ticks] == [
        ("1.0", ("gap", "inferred_ball")), ("1.1", ("gap", "inferred_ball")), ("1.2", ("gap",))]
    assert ticks[0].ts == 256 and 256 < ticks[1].ts < 356 and ticks[2].ts == 356


def test_runs_added_in_steps_are_one_ball():
    # WI vs IND: ball 1.4 (never read, inferred at 432 s) scored 2 runs shown
    # as 6-1 -> 7-1 -> 8-1, three seconds apart; ball 1.5 (read at 473 s)
    # scored 3, shown as 9-1, 10-1, 11-1 four seconds apart.
    ticks = [BallTick(432, 1, Overs(1, 4), ("inferred_ball",)), tick(473, 1, 5)]
    events = [event(432, (6, 1), (7, 1)), event(435, (7, 1), (8, 1)),
              event(473, (8, 1), (9, 1)), event(477, (9, 1), (10, 1)), event(481, (10, 1), (11, 1))]
    rows = align(events, ticks, TOLERANCE)
    assert [(r.over, r.runs_delta, r.score_before, r.score_after, r.is_extra_delivery) for r in rows] == [
        ("1.4", 2, "6-1", "8-1", False), ("1.5", 3, "8-1", "11-1", False)]


def test_steps_without_a_ball_make_one_extra_row():
    rows = align([event(100, (6, 1), (7, 1)), event(103, (7, 1), (8, 1))],
                 [tick(40, 1, 3)], TOLERANCE)
    assert [(r.over, r.runs_delta) for r in rows] == [("1.3", 0), ("1.3+", 2)]


def test_first_overs_value_is_a_ball_when_the_score_changes_with_it():
    # WI vs IND: 0.1 and the wicket 0-0 -> 0-1 both first appear at 5 s
    rows = align([event(5, (0, 0), (0, 1))], [tick(127, 0, 2)], TOLERANCE,
                 initial_over=Overs(0, 1), initial_over_ts=5)
    assert [(r.over, r.is_extra_delivery, r.wickets_delta) for r in rows] == [
        ("0.1", False, 1), ("0.2", False, 0)]


def test_first_overs_value_is_not_a_ball_without_a_score_change():
    # The video starts on 16.3; the next change is a minute later on 16.4
    rows = align([event(60, (100, 2), (101, 2))], [tick(61, 16, 4)], TOLERANCE,
                 initial_over=Overs(16, 3), initial_over_ts=0)
    assert [r.over for r in rows] == ["16.4"]


def test_dot_balls_show_the_score_at_the_time():
    rows = align([event(100, (17, 2), (23, 2))],
                 [tick(40, 2, 2), tick(101, 2, 3), tick(150, 2, 4)], TOLERANCE, initial_score="17-2")
    assert [(r.over, r.score_before, r.score_after) for r in rows] == [
        ("2.2", "17-2", "17-2"), ("2.3", "17-2", "23-2"), ("2.4", "23-2", "23-2")]


def test_score_change_while_the_overs_were_unreadable_belongs_to_that_ball():
    # PAK vs ENG: 3.5 last seen at 1076 s, a single shown at 1093 s, and
    # "4 /20" first read at 1167 s: the single was ball 4.0, not an extra.
    ticks = [BallTick(1063, 1, Overs(3, 5)), BallTick(1167, 1, Overs(4, 0), before_last_seen=1076)]
    rows = align([event(1093, (28, 0), (29, 0))], ticks, TOLERANCE)
    assert [(r.over, r.runs_delta, r.is_extra_delivery) for r in rows] == [
        ("3.5", 0, False), ("4.0", 1, False)]


def test_a_wide_while_the_old_overs_still_show_stays_an_extra():
    # PAK vs ENG: 20-0 -> 21-0 at 867 s while 3.0 was still read until 886 s
    ticks = [BallTick(794, 1, Overs(3, 0)), BallTick(902, 1, Overs(3, 1), before_last_seen=886)]
    rows = align([event(867, (20, 0), (21, 0)), event(902, (21, 0), (25, 0))], ticks, TOLERANCE)
    assert [(r.over, r.is_extra_delivery, r.label) for r in rows] == [
        ("3.0", False, NO_BOUNDARY), ("3.0+", True, NO_BOUNDARY), ("3.1", False, FOUR)]


def test_dot_balls_follow_a_score_correction():
    # PAK vs ENG: the broadcaster's 2-1 was replaced by 3-0 at 273 s (no event)
    rows = align([event(209, (2, 0), (2, 1))],
                 [tick(209, 1, 0), tick(288, 1, 1), tick(321, 1, 2)], TOLERANCE,
                 score_resets=[(273, "3-0")])
    assert [(r.over, r.score_before, r.score_after) for r in rows] == [
        ("1.0", "2-0", "2-1"), ("1.1", "3-0", "3-0"), ("1.2", "3-0", "3-0")]


def test_normal_change_still_gives_one_tick():
    from boundary_check.align import ticks_from_change
    from boundary_check.stabilizer import Change

    change = Change(ts=50, before=Overs(1, 4), after=Overs(1, 5), innings=1, confidence=0.9,
                    before_last_seen=48)
    assert [str(t.over) for t in ticks_from_change(change)] == ["1.5"]


def test_no_overs_box_gives_one_row_per_event():
    events = [event(100, (140, 3), (146, 3)), event(50, (139, 3), (140, 3))]
    rows = align(events, None, TOLERANCE)
    assert [r.label for r in rows] == [NO_BOUNDARY, SIX]   # sorted by time
    assert all(r.over == "" and not r.is_extra_delivery for r in rows)
