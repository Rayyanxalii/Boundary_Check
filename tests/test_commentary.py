"""commentary_to_truth on short, made-up commentary in the two common layouts."""

import csv

from boundary_check.classify import FOUR, NO_BOUNDARY, SIX
from tools.commentary_to_truth import main, parse_commentary

# One line per ball, oldest first (Cricbuzz-like)
ONE_LINE_OLDEST_FIRST = """\
16.1 Khan to Ali, no run, defended back to the bowler
16.2 Khan to Ali, FOUR, driven through cover
16.3 Khan to Ali, 1 run, the fielder had to run four metres for it
16.4 Khan to Raza, wide, down the leg side
16.4 Khan to Raza, SIX, over long-on
Only 2.5 overs left now and the crowd is loud.
16.5 Khan to Raza, 1 run
"""

# Over number on its own line, then a runs marker, then the result line,
# newest first (ESPNcricinfo-like)
SEPARATE_LINES_NEWEST_FIRST = """\
19.4
6
Bowler to Batter, SIX runs, that wins it
19.3
6
Bowler to Batter, SIX runs
19.2
1nb
Bowler to Batter, no ball, 1 run
19.2
•
Bowler to Batter, no run
19.1
4
Bowler to Batter, FOUR runs
"""


def test_one_line_layout():
    balls, skipped = parse_commentary(ONE_LINE_OLDEST_FIRST, innings=1)
    assert [(b.over, b.is_extra, b.label) for b in balls] == [
        ("16.1", False, NO_BOUNDARY), ("16.2", False, FOUR), ("16.3", False, NO_BOUNDARY),
        ("16.4", True, NO_BOUNDARY), ("16.4", False, SIX), ("16.5", False, NO_BOUNDARY)]
    assert skipped == 0  # "2.5 overs" does not start a line, so it is not even a candidate


def test_lowercase_four_in_prose_is_not_a_boundary():
    balls, _ = parse_commentary(ONE_LINE_OLDEST_FIRST, innings=1)
    assert balls[2].label == NO_BOUNDARY   # "...run four metres..."


def test_newest_first_layout_is_reversed():
    balls, _ = parse_commentary(SEPARATE_LINES_NEWEST_FIRST, innings=2)
    assert [(b.over, b.is_extra, b.label) for b in balls] == [
        ("19.1", False, FOUR), ("19.2", False, NO_BOUNDARY), ("19.2", True, NO_BOUNDARY),
        ("19.3", False, SIX), ("19.4", False, SIX)]
    assert all(b.innings == 2 for b in balls)


def test_number_at_line_start_without_bowler_is_skipped():
    text = "16.1 Khan to Ali, FOUR\n2.5 overs to go in this spell.\n16.2 Khan to Ali, no run\n"
    balls, skipped = parse_commentary(text, innings=1)
    assert [b.over for b in balls] == ["16.1", "16.2"]
    assert skipped == 1


def test_cli_one_file_per_innings(tmp_path):
    inn1 = tmp_path / "inn1.txt"
    inn2 = tmp_path / "inn2.txt"
    inn1.write_text(ONE_LINE_OLDEST_FIRST, encoding="utf-8")
    inn2.write_text(SEPARATE_LINES_NEWEST_FIRST, encoding="utf-8")
    out = tmp_path / "truth.csv"

    assert main(["--commentary", str(inn1), str(inn2), "--out", str(out)]) == 0
    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["innings"] for r in rows] == ["1"] * 6 + ["2"] * 5
    assert rows[3]["is_extra"] == "1" and rows[4]["label"] == SIX
