import pytest

from boundary_check.classify import FOUR, NO_BOUNDARY, SIX, classify_change, classify_delta
from boundary_check.parse import Score
from boundary_check.stabilizer import Change


# Every row of the table in spec section 1
@pytest.mark.parametrize("runs, wickets, label, flags", [
    (6, 0, SIX, ()),
    (7, 0, SIX, ()),                       # six off a no-ball
    (4, 0, FOUR, ()),
    (5, 0, NO_BOUNDARY, ("ambiguous_5",)),
    (1, 0, NO_BOUNDARY, ()),
    (2, 0, NO_BOUNDARY, ()),
    (3, 0, NO_BOUNDARY, ()),
    (4, 1, NO_BOUNDARY, ("wicket",)),
    (6, 1, NO_BOUNDARY, ("wicket",)),
    (0, 1, NO_BOUNDARY, ("wicket",)),
])
def test_classify_delta(runs, wickets, label, flags):
    assert classify_delta(runs, wickets) == (label, flags)


def test_classify_change_computes_deltas():
    change = Change(ts=10.0, before=Score(142, 3), after=Score(148, 3), innings=1, confidence=0.9)
    event = classify_change(change)
    assert (event.runs_delta, event.wickets_delta, event.label) == (6, 0, SIX)
    assert event.ts == 10.0 and event.confidence == 0.9


def test_gap_change_is_never_a_boundary():
    change = Change(ts=10.0, before=Score(100, 2), after=Score(112, 2), innings=1,
                    confidence=0.9, flags=("gap",))
    event = classify_change(change)
    assert event.label == NO_BOUNDARY
    assert event.flags == ("gap",)
