"""The match situation at the start of the video, read from the scoreboard.

The commentary module needs to know where the match stands when the video
starts: the score, how many overs were already bowled, and in a chase the
target and the match length. A person had to type these in; this reads them.

Two sources:
1. **Start score and overs** come from the run itself: the first ball row's
   `score_before` and `over` (align() has already handled corrections and
   extras), or the first readable value if no ball was found.
2. **Target, total overs and innings** come from the chase graphic next to the
   scoreboard ("TO WIN · RUNS 8 · BALLS 5", "NEED 19 MORE RUNS FROM 6 BALLS"),
   found in the same bottom-strip OCR text the find pass uses, and from a
   "/20" written after the overs ("2.4 /20").
   - target      = score at that moment + runs needed
   - total overs = (balls bowled at that moment + balls left) / 6
   - innings     = 2 when a target was found (a chase), else unknown
   Each frame gives its own answer; the most common one wins, so a single
   misread does not count.

Like locate.py, the text logic runs no OCR, so it is tested with made-up pieces.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from .align import BallRow
from .locate import FrameText, TextPiece
from .parse import MAX_RUNS, parse_score

# Words that only appear in a chase graphic. "RUNS" alone is not enough: a
# batter card ("RUNS 45 BALLS 30") also has it.
CHASE_WORDS = ("TO WIN", "NEED", "REQUIRE", "TARGET", "FROM", "WIN BY")
_RUNS_WORD = re.compile(r"\bRUNS?\b")
_BALLS_WORD = re.compile(r"\bBALLS?\b")
_TARGET_WORD = re.compile(r"\bTARGET\b")
_NUMBER_BEFORE = re.compile(r"(\d{1,3})\s*(?:MORE\s+)?(?:RUNS?|BALLS?)\b")   # "13 RUNS", "19 MORE RUNS"
_NUMBER_AFTER = re.compile(r"\bTARGET\s*:?\s*(\d{1,3})\b")                     # "TARGET 202"
_NUMBER_ONLY = re.compile(r"\d{1,3}")
_TOTAL_OVERS = re.compile(r"/\s*(\d{1,2})\s*$")                                # "2.4 /20"

MAX_BALLS_LEFT = 300      # 50 overs
MAX_TOTAL_OVERS = 50
LEFT_GAP_HEIGHTS = 3.0    # a number left of its label: at most this many text heights away
BELOW_GAP_HEIGHTS = 2.5   # a number below its label: at most this far down
READING_MATCH_SEC = 1.0   # a frame's score is the per-second reading this close in time


@dataclass(frozen=True)
class ChaseText:
    """What one frame's chase graphic said. None = not shown or not readable."""
    ts: float
    runs_needed: int | None = None
    balls_left: int | None = None
    target: int | None = None          # written out directly ("TARGET 202")


@dataclass
class MatchSituation:
    """Where the match stood when the video started. None = could not be read."""
    start_runs: int | None = None
    start_wickets: int | None = None
    start_overs: int | None = None     # completed overs before the first ball in the video
    start_balls: int | None = None     # balls into the current over (0-5)
    target: int | None = None
    total_overs: int | None = None
    innings: int | None = None
    # How each value was found, for summary.txt and checking by hand
    notes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- one frame

def chase_text(frame: FrameText) -> ChaseText:
    """Read runs needed, balls left and a written target from one frame's text."""
    pieces = [p for p in frame.pieces if p.text.strip()]
    whole = " ".join(_upper(p) for p in pieces)
    if not any(word in whole for word in CHASE_WORDS):
        return ChaseText(frame.ts)
    return ChaseText(
        frame.ts,
        runs_needed=_labelled_number(pieces, _RUNS_WORD, MAX_RUNS),
        balls_left=_labelled_number(pieces, _BALLS_WORD, MAX_BALLS_LEFT),
        target=_target_number(pieces),
    )


def _labelled_number(pieces: Sequence[TextPiece], label: re.Pattern, maximum: int) -> int | None:
    """The number that belongs to a label such as RUNS: written in the same
    piece ("13 RUNS"), in a separate piece just left of it on the same line
    ("19" "MORE RUNS"), or just below it ("RUNS" over "8")."""
    for piece in pieces:
        text = _upper(piece)
        if not label.search(text):
            continue
        same = [int(m.group(1)) for m in _NUMBER_BEFORE.finditer(text)
                if label.search(m.group(0))]
        if same:
            return _within(same[0], maximum)
        number = _nearest_number(piece, pieces)
        if number is not None:
            return _within(number, maximum)
    return None


def _target_number(pieces: Sequence[TextPiece]) -> int | None:
    for piece in pieces:
        text = _upper(piece)
        if not _TARGET_WORD.search(text):
            continue
        m = _NUMBER_AFTER.search(text)
        if m:
            return _within(int(m.group(1)), MAX_RUNS)
        x, y, w, h = piece.box
        right = [p for p in pieces if _is_number(p) and _same_line(piece, p)
                 and 0 <= p.box[0] - (x + w) <= LEFT_GAP_HEIGHTS * h]
        if right:
            return _within(int(_digits(min(right, key=lambda p: p.box[0]))), MAX_RUNS)
    return None


def _nearest_number(label: TextPiece, pieces: Sequence[TextPiece]) -> int | None:
    x, y, w, h = label.box
    best, best_gap = None, None
    for p in pieces:
        if p is label or not _is_number(p):
            continue
        px, py, pw, ph = p.box
        if _same_line(label, p) and px + pw <= x + h:                       # to the left
            gap = (x - (px + pw)) / h
            limit = LEFT_GAP_HEIGHTS
        elif py >= y + h / 2 and px < x + w and px + pw > x:                 # below, overlapping
            gap = (py - (y + h)) / h
            limit = BELOW_GAP_HEIGHTS
        else:
            continue
        if -0.5 <= gap <= limit and (best_gap is None or gap < best_gap):
            best, best_gap = int(_digits(p)), gap
    return best


def _same_line(a: TextPiece, b: TextPiece) -> bool:
    ay, ah, by, bh = a.box[1], a.box[3], b.box[1], b.box[3]
    overlap = min(ay + ah, by + bh) - max(ay, by)
    return overlap >= 0.5 * min(ah, bh)


def _is_number(piece: TextPiece) -> bool:
    return bool(_NUMBER_ONLY.fullmatch(_digits(piece)))


def _digits(piece: TextPiece) -> str:
    return piece.text.strip()


def _upper(piece: TextPiece) -> str:
    return piece.text.strip().upper()


def _within(value: int, maximum: int) -> int | None:
    return value if 0 <= value <= maximum else None


# ---------------------------------------------------------- the whole video

def start_state(balls: Sequence[BallRow], readings: Sequence) -> MatchSituation:
    """Score and overs just before the first ball in the video."""
    situation = MatchSituation()
    first = balls[0] if balls else None

    score = parse_score(first.score_before) if first and first.score_before else None
    if score is not None:
        situation.notes["start score"] = f"score before the first ball ({first.score_before})"
    else:
        reading = next((r for r in readings if r.score is not None), None)
        if reading is not None:
            score = reading.score
            situation.notes["start score"] = f"first score read ({score}, at {reading.ts:.0f} s)"
    if score is not None:
        situation.start_runs, situation.start_wickets = score.runs, score.wickets

    before = _balls_before(first) if first else None
    if before is not None:
        situation.notes["start overs"] = f"the first ball is {first.over}"
    else:
        reading = next((r for r in readings if getattr(r, "overs", None) is not None), None)
        if reading is not None:
            before = reading.overs.balls
            situation.notes["start overs"] = f"first overs read ({reading.overs}, at {reading.ts:.0f} s)"
    if before is not None:
        situation.start_overs, situation.start_balls = divmod(before, 6)
    return situation


def _balls_before(row: BallRow) -> int | None:
    """Legal balls bowled before this row. "19.1" -> 114; an extra "16.3+" -> 99."""
    m = re.fullmatch(r"(\d{1,2})\.([0-5])(\+?)", (row.over or "").strip())
    if not m:
        return None
    shown = int(m.group(1)) * 6 + int(m.group(2))
    # The scoreboard shows the overs AFTER a legal ball, so the ball itself is one back.
    return shown if m.group(3) else shown - 1


def match_situation(balls: Sequence[BallRow], readings: Sequence,
                    chases: Sequence[ChaseText]) -> MatchSituation:
    """Everything together: start state, plus target / total overs / innings.

    `chases` is chase_text() of each OCR'd frame (from the find pass, from
    scoreboard.json, or from a few extra frames).
    """
    situation = start_state(balls, readings)

    targets = []
    totals = []
    for chase in chases:
        reading = _reading_near(readings, chase.ts)
        if chase.target is not None:
            targets.append(chase.target)
        elif chase.runs_needed is not None and reading is not None and reading.score is not None:
            targets.append(reading.score.runs + chase.runs_needed)
        if (chase.balls_left is not None and reading is not None
                and getattr(reading, "overs", None) is not None):
            total_balls = reading.overs.balls + chase.balls_left
            if total_balls % 6 == 0 and 0 < total_balls // 6 <= MAX_TOTAL_OVERS:
                totals.append(total_balls // 6)

    for reading in readings:   # "2.4 /20": the match length written after the overs
        m = _TOTAL_OVERS.search((getattr(reading, "overs_text", None) or "").strip())
        if m and 0 < int(m.group(1)) <= MAX_TOTAL_OVERS:
            totals.append(int(m.group(1)))

    target = _most_common(targets)
    if target is not None and (situation.start_runs is None or target > situation.start_runs):
        situation.target = target
        situation.innings = 2
        situation.notes["target"] = _vote_note(targets, target, "from the chase graphic")
        situation.notes["innings"] = "2 (a target was shown: this is a chase)"
    total = _most_common(totals)
    if total is not None:
        situation.total_overs = total
        situation.notes["total overs"] = _vote_note(totals, total, "balls left + balls bowled, or /N")
    return situation


def _reading_near(readings: Sequence, ts: float):
    """The readable score reading closest to `ts`, within READING_MATCH_SEC, or
    within the gap between readings if that is bigger (readings every 2 s can be
    up to 1 s away from any moment, so the limit grows with the gap)."""
    gap = readings[1].ts - readings[0].ts if len(readings) > 1 else 0.0
    limit = max(READING_MATCH_SEC, gap)
    near = [r for r in readings if abs(r.ts - ts) <= limit and r.score is not None]
    return min(near, key=lambda r: abs(r.ts - ts)) if near else None


def _most_common(values: list[int]) -> int | None:
    if not values:
        return None
    counts = Counter(values).most_common()
    # A tie between different answers means the frames disagree: trust neither.
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return None
    return counts[0][0]


def _vote_note(values: list[int], chosen: int, how: str) -> str:
    return f"{chosen}, {how} ({values.count(chosen)} of {len(values)} frames agree)"


def summary_lines(situation: MatchSituation) -> list[str]:
    def show(value, suffix=""):
        return "not found" if value is None else f"{value}{suffix}"

    score = (f"{situation.start_runs}-{situation.start_wickets}"
             if situation.start_runs is not None else "not found")
    overs = (f"{situation.start_overs}.{situation.start_balls}"
             if situation.start_overs is not None else "not found")
    lines = ["Match situation at the start of the video:",
             f"  score {score}, overs {overs}, target {show(situation.target)}, "
             f"total overs {show(situation.total_overs)}, innings {show(situation.innings)}"]
    lines += [f"  {key}: {note}" for key, note in situation.notes.items()]
    return lines
