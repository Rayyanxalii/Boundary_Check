from boundary_check.parse import Overs, Score
from boundary_check.stabilizer import Stabilizer, overs_validator, score_validator


def score_stab(correction_seconds=0, **kwargs):
    # Self-correction is off unless a test turns it on, so the older tests
    # check the spec's rules on their own.
    return Stabilizer(score_validator(max_run_jump=7), min_consistent_readings=2,
                      long_gap_seconds=60, correction_seconds=correction_seconds, **kwargs)


def overs_stab():
    return Stabilizer(overs_validator(), min_consistent_readings=2, long_gap_seconds=60)


def feed(stab, readings, context=None):
    """readings: list of (ts, value). Returns every Change emitted."""
    changes = []
    for ts, value in readings:
        change = stab.update(ts, value, context=context)
        if change is not None:
            changes.append(change)
    return changes


def S(runs, wickets):
    return Score(runs, wickets)


# ---------------------------------------------------------------- score

def test_steady_then_new_value_gives_one_change_at_first_sighting():
    stab = score_stab()
    readings = [(t, S(100, 2)) for t in range(0, 5)] + [(5, S(106, 2)), (6, S(106, 2)), (7, S(106, 2))]
    changes = feed(stab, readings)
    assert len(changes) == 1
    assert changes[0].ts == 5               # first time 106-2 was seen, not when confirmed
    assert changes[0].before == S(100, 2)
    assert changes[0].after == S(106, 2)
    assert changes[0].flags == ()


def test_first_value_sets_baseline_without_an_event():
    stab = score_stab()
    assert feed(stab, [(0, S(50, 1)), (1, S(50, 1)), (2, S(50, 1))]) == []
    assert stab.stable_value == S(50, 1)


def test_single_frame_flicker_is_ignored():
    stab = score_stab()
    readings = [(0, S(100, 2)), (1, S(100, 2)), (2, S(180, 2)), (3, S(100, 2)), (4, S(100, 2))]
    assert feed(stab, readings) == []
    assert stab.stable_value == S(100, 2)


def test_none_gaps_do_not_break_a_confirmation():
    stab = score_stab()
    readings = [(0, S(100, 2)), (1, S(100, 2)), (2, S(104, 2)), (3, None), (4, None), (5, S(104, 2))]
    changes = feed(stab, readings)
    assert len(changes) == 1
    assert changes[0].ts == 2


def test_decreasing_value_is_rejected():
    stab = score_stab()
    readings = [(0, S(100, 2)), (1, S(100, 2)), (2, S(96, 2)), (3, S(96, 2)),
                (4, S(100, 1)), (5, S(100, 1))]
    assert feed(stab, readings) == []
    assert stab.stable_value == S(100, 2)


def test_big_jump_rejected_after_short_gap():
    stab = score_stab()
    readings = [(0, S(100, 2)), (1, S(100, 2)), (6, S(112, 2)), (7, S(112, 2))]
    assert feed(stab, readings) == []
    assert stab.stable_value == S(100, 2)


def test_big_jump_accepted_with_gap_flag_after_long_gap():
    stab = score_stab()
    readings = [(0, S(100, 2)), (1, S(100, 2)), (121, S(112, 2)), (122, S(112, 2))]
    changes = feed(stab, readings)
    assert len(changes) == 1
    assert changes[0].flags == ("gap",)


def test_steady_score_on_screen_is_not_a_gap():
    # 3 minutes with no score change, but the score was visible the whole
    # time, so a big jump is still an OCR error, not a gap.
    stab = score_stab()
    readings = [(t, S(100, 2)) for t in range(0, 180)] + [(180, S(112, 2)), (181, S(112, 2))]
    assert feed(stab, readings) == []


def test_innings_reset_emits_no_event_and_counts_the_innings():
    stab = score_stab()
    feed(stab, [(0, S(180, 6)), (1, S(180, 6))])
    changes = feed(stab, [(900, S(0, 0)), (901, S(0, 0))], context=Overs(0, 0))
    assert changes == []
    assert stab.innings == 2
    assert stab.stable_value == S(0, 0)

    # Scoring carries on normally in the new innings
    changes = feed(stab, [(930, S(4, 0)), (931, S(4, 0))], context=Overs(0, 1))
    assert len(changes) == 1
    assert changes[0].innings == 2


def test_low_misread_mid_innings_is_not_an_innings_reset():
    # "14-0" misread for "145-0" while the overs show 16.2
    stab = score_stab()
    feed(stab, [(0, S(145, 0)), (1, S(145, 0))])
    feed(stab, [(2, S(14, 0)), (3, S(14, 0))], context=Overs(16, 2))
    assert stab.innings == 1
    assert stab.stable_value == S(145, 0)


def test_misread_starting_score_is_corrected():
    # The sample video: the scorebar slides in and is read as "4-6" at first,
    # then the real "137-6" is rejected as a +133 jump, again and again.
    stab = score_stab(correction_seconds=10)
    feed(stab, [(0, S(4, 6)), (1, S(4, 6)), (2, S(4, 6))])
    changes = feed(stab, [(t, S(137, 6)) for t in range(3, 20)])
    assert changes == []                                   # never an event
    assert stab.stable_value == S(137, 6)
    assert [(c.before, c.after) for c in stab.corrections] == [(S(4, 6), S(137, 6))]
    # 137-6 first appeared at t=3. It is re-checked each time it is confirmed
    # (every 2nd reading: t=4, 6, ...), so the first check 10 s later is t=14.
    assert stab.corrections[0].ts == 14

    # Scoring then works normally
    changes = feed(stab, [(38, S(143, 6)), (39, S(143, 6))])
    assert [(c.before, c.after) for c in changes] == [(S(137, 6), S(143, 6))]


def test_no_correction_while_the_stable_value_still_shows():
    # A misread flickers for a few seconds at a time, but the real score keeps
    # coming back, so it is never replaced.
    stab = score_stab(correction_seconds=10)
    feed(stab, [(0, S(100, 2)), (1, S(100, 2))])
    readings = []
    for block in range(4):
        start = 2 + block * 8
        readings += [(start + i, S(180, 2)) for i in range(6)] + [(start + 6, S(100, 2))]
    feed(stab, readings)
    assert stab.stable_value == S(100, 2) and stab.corrections == []


def test_correction_can_be_switched_off():
    stab = score_stab(correction_seconds=0)
    feed(stab, [(0, S(4, 6)), (1, S(4, 6))] + [(t, S(137, 6)) for t in range(2, 40)])
    assert stab.stable_value == S(4, 6)


def test_overs_are_corrected_too():
    stab = Stabilizer(overs_validator(), 2, 60, correction_seconds=10)
    feed(stab, [(0, Overs(9, 2)), (1, Overs(9, 2))])           # "19.2" read as "9.2"
    feed(stab, [(t, Overs(19, 2)) for t in range(2, 15)])
    assert stab.stable_value == Overs(19, 2)


def test_confidence_is_mean_of_confirming_readings():
    stab = score_stab()
    stab.update(0, S(100, 2), 0.9)
    stab.update(1, S(100, 2), 0.9)
    stab.update(2, S(104, 2), 0.8)
    change = stab.update(3, S(104, 2), 0.6)
    assert abs(change.confidence - 0.7) < 1e-9


# ---------------------------------------------------------------- overs

def test_overs_one_ball_steps_are_accepted_including_end_of_over():
    stab = overs_stab()
    readings = [(0, Overs(16, 4)), (1, Overs(16, 4)),
                (30, Overs(16, 5)), (31, Overs(16, 5)),
                (60, Overs(17, 0)), (61, Overs(17, 0))]
    changes = feed(stab, readings)
    assert [str(c.after) for c in changes] == ["16.5", "17.0"]


def test_overs_skip_rejected_after_short_gap_and_flagged_after_long_gap():
    stab = overs_stab()
    feed(stab, [(0, Overs(16, 1)), (1, Overs(16, 1))])
    assert feed(stab, [(20, Overs(16, 3)), (21, Overs(16, 3))]) == []

    stab = overs_stab()
    feed(stab, [(0, Overs(16, 1)), (1, Overs(16, 1))])
    changes = feed(stab, [(120, Overs(16, 3)), (121, Overs(16, 3))])
    # A few balls skipped after a long gap: the ones in between are inferred
    assert len(changes) == 1 and changes[0].flags == ("gap", "inferred_ball")


def test_unread_end_of_over_is_accepted_and_flagged():
    # WI vs IND: "1.5", then the lone digit "2" is never read (None), then "2.1"
    stab = overs_stab()
    feed(stab, [(0, Overs(1, 5)), (1, Overs(1, 5)), (2, Overs(1, 5))])
    feed(stab, [(t, None) for t in range(3, 60)])
    changes = feed(stab, [(60, Overs(2, 1)), (61, Overs(2, 1))])
    assert len(changes) == 1
    assert changes[0].flags == ("inferred_ball",)
    assert (changes[0].before, changes[0].after) == (Overs(1, 5), Overs(2, 1))
    assert changes[0].before_last_seen == 2


def test_missed_progress_is_reported_when_corrected():
    # WI vs IND: 1.3, then 1.4 never read, then 1.5 read for over 10 s.
    # Rejected at first (a two-ball jump inside an over), then corrected,
    # and reported as a change so ball 1.4 can be added.
    from boundary_check.stabilizer import make_overs_stabilizer
    from boundary_check.config import Settings
    stab = make_overs_stabilizer(Settings())
    feed(stab, [(400, Overs(1, 3)), (401, Overs(1, 3)), (431, Overs(1, 3))])
    changes = feed(stab, [(t, Overs(1, 5)) for t in range(473, 490)])
    assert len(changes) == 1
    assert changes[0].flags == ("inferred_ball",)
    assert (changes[0].ts, changes[0].before_last_seen) == (473, 431)
    assert stab.corrections == []


def test_a_big_forward_misread_is_still_corrected_silently():
    # 19.2 misread as 9.2 at the start: the jump to 19.2 is 60 balls, not
    # missed progress, so no balls are invented.
    from boundary_check.stabilizer import make_overs_stabilizer
    from boundary_check.config import Settings
    stab = make_overs_stabilizer(Settings())
    feed(stab, [(0, Overs(9, 2)), (1, Overs(9, 2))])
    assert feed(stab, [(t, Overs(19, 2)) for t in range(2, 20)]) == []
    assert [(c.before, c.after) for c in stab.corrections] == [(Overs(9, 2), Overs(19, 2))]


def test_two_ball_jump_inside_an_over_is_still_rejected():
    stab = overs_stab()
    feed(stab, [(0, Overs(1, 2)), (1, Overs(1, 2))])
    assert feed(stab, [(20, Overs(1, 4)), (21, Overs(1, 4))]) == []


def test_overs_decrease_rejected_but_new_innings_accepted():
    stab = overs_stab()
    feed(stab, [(0, Overs(16, 4)), (1, Overs(16, 4))])
    assert feed(stab, [(2, Overs(16, 3)), (3, Overs(16, 3))]) == []

    feed(stab, [(900, Overs(0, 0)), (901, Overs(0, 0))], context=S(0, 0))
    assert stab.innings == 2
    assert stab.stable_value == Overs(0, 0)
