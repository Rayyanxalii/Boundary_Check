import pytest

from boundary_check.parse import Overs, Score, parse_overs, parse_score, parse_scorebar


@pytest.mark.parametrize("text, expected", [
    ("145-3", Score(145, 3)),
    ("145/3", Score(145, 3)),
    (" 145 - 3 ", Score(145, 3)),
    ("0-0", Score(0, 0)),
    ("l45-3", Score(145, 3)),   # look-alike letter cleaned to a digit
    ("12-3-0", None),           # impossible string (paper §4.4)
    ("1453", None),             # separator missing
    ("187", None),              # bare number (all-out display) never parses
    ("145-11", None),           # more than 10 wickets
    ("501-2", None),            # runs above the sanity limit
    ("", None),
    (None, None),
])
def test_parse_score_runs_first(text, expected):
    assert parse_score(text) == expected


def test_parse_score_wickets_first():
    assert parse_score("3/145", score_format="wickets_first") == Score(145, 3)


def test_parse_score_respects_separators():
    assert parse_score("145-3", separators="/") is None
    assert parse_score("145/3", separators="/") == Score(145, 3)


@pytest.mark.parametrize("text, expected", [
    ("16.4", Overs(16, 4)),
    ("0.1", Overs(0, 1)),
    ("O.1", Overs(0, 1)),   # letter O read instead of zero
    ("16.6", None),         # only 6 balls in an over (0..5)
    ("116.4", None),
    ("16", Overs(16, 0)),   # bare number at the start of a video (no previous value)
    ("", None),
])
def test_parse_overs(text, expected):
    assert parse_overs(text) == expected


@pytest.mark.parametrize("text, previous, expected", [
    # The total overs shown after the score: PAK vs ENG test video
    ("2.4 /20", None, Overs(2, 4)),
    ("2.4/20", None, Overs(2, 4)),
    ("1 /20", Overs(0, 5), Overs(1, 0)),      # completed over: bare 1 + /20
    ("2.4 20", None, Overs(2, 4)),            # slash lost
    ("1.4 /", None, Overs(1, 4)),             # box caught only a sliver of "/20"
    ("/20", None, None),
    ("20", Overs(19, 5), Overs(20, 0)),       # a plain 20 is never cut
    # Decimal point lost: accepted only as the same or the next ball
    ("24", Overs(2, 3), Overs(2, 4)),
    ("24", Overs(2, 4), Overs(2, 4)),
    ("24", Overs(2, 1), None),                # 3 balls on: not believable
    ("15", Overs(1, 4), Overs(1, 5)),
    ("15", Overs(14, 5), Overs(15, 0)),       # same digits, other context: 15.0
    ("10", Overs(0, 5), Overs(1, 0)),
    ("105", Overs(10, 4), Overs(10, 5)),
    ("02", None, Overs(0, 2)),                # leading zero: can only be 0.2
    # No previous value: the start-of-video rule for a bare number applies
    # (24.0). If the screen really showed 2.4, self-correction fixes it.
    ("24", None, Overs(24, 0)),
    ("27", Overs(2, 6 - 1), None),            # ball 7 does not exist
])
def test_overs_as_ocr_actually_reads_them(text, previous, expected):
    assert parse_overs(text, previous=previous) == expected


def test_bare_overs_accepted_at_start_or_right_after_x_5():
    assert parse_overs("17", previous=None) == Overs(17, 0)
    assert parse_overs("17", previous=Overs(16, 5)) == Overs(17, 0)
    assert parse_overs("17", previous=Overs(17, 0)) == Overs(17, 0)   # unchanged
    # Mid-video, a bare number may be "17.3" with the ".3" lost: never guess.
    assert parse_overs("17", previous=Overs(16, 4)) is None
    assert parse_overs("17", previous=Overs(17, 2)) is None


@pytest.mark.parametrize("text, expected", [
    ("137-6 19", (Score(137, 6), Overs(19, 0))),         # bare 19 at the start (no previous)
    ("149-6 19.2", (Score(149, 6), Overs(19, 2))),
    ("149 - 6  19 .2", (Score(149, 6), Overs(19, 2))),   # OCR gaps inside numbers
    ("145-3 (16.4)", (Score(145, 3), Overs(16, 4))),
    ("145-3", (Score(145, 3), None)),                    # overs not shown / lost
    ("145-3 xx", (Score(145, 3), None)),                 # overs part unreadable
    ("149-619.2", (Score(149, 6), Overs(19, 2))),        # space lost: still one valid split
    ("137-1019.2", (Score(137, 10), Overs(19, 2))),      # 10 wickets
    ("6 19.2", (None, None)),                            # only the end of a score: never half-read
    ("11 137-6 19.2", (None, None)),                     # junk in front
    ("", (None, None)),
])
def test_parse_scorebar(text, expected):
    assert parse_scorebar(text) == expected


def test_parse_scorebar_wickets_first():
    assert parse_scorebar("3/145 16.4", score_format="wickets_first") == (Score(145, 3), Overs(16, 4))


def test_parse_scorebar_uses_previous_overs_for_a_bare_number():
    assert parse_scorebar("137-6 19", previous=Overs(19, 3)) == (Score(137, 6), None)


def test_display_strings():
    assert str(Score(145, 3)) == "145-3"
    assert str(Overs(16, 4)) == "16.4"
    assert Overs(16, 5).balls + 1 == Overs(17, 0).balls
