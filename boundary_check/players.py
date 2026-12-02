"""Who faced and who bowled each ball: the players' names from the scoreboard.

Many scoreboards show the two batters at the crease, each with their score:
"AZAM KHAN 14 12", "SURYAKUMAR 0 (2)", "Rizwan 1* (6)". This module reads them
and works out, for every ball, which batter faced it:

1. **Asterisk.** Some scoreboards put a "*" by the batter on strike ("Rizwan 1*";
   OCR sometimes reads it as '"'). In the picture just before the ball, the
   batter with the star is the one facing.
2. **Whose numbers changed.** A batter's runs or balls go up only when they face a
   ball, so between the picture before the ball and the one before the next ball,
   exactly one batter's numbers change: that batter faced it. (Digits are often
   stuck together, "41" for 4 runs off 1 ball, so the number text is compared as
   a whole instead of being split into runs and balls.)
3. **Left the crease.** A batter who is in the picture before a wicket ball but
   gone from the one after was out, and was facing.

Wides do not change a batter's numbers, so they get no name, which is right: the
batter played no shot.

Things that look like a name next to numbers but are not a batter are dropped:
a bowler's figures have a "-" ("JOSEPH 0-0 (0.2)"), labels are on a word list
("THIS OVER 00"), a number followed by a label is part of that label ("WEST INDIES
19 MORE RUNS"), commentators have no numbers, and a picture only counts when it
shows exactly two batters (there are always two at the crease).

The bowler is read from the same pictures, when the scoreboard shows one: a name
with figures wickets-runs (overs), "Willey 0-1 (0.2)", "JOSEPH 0-0 (0.2)". Who bowled
the ball: the only bowler shown; or, when two are shown, the one whose figures
changed after the ball, or the one in the middle of an over ("0.2"). A bowler bowls
a whole over, so balls of the same over without a clear reading get the same name.

Like locate.py, this runs no OCR, so it is tested with the real text pieces.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .locate import FrameText, TextPiece

# Words that appear next to numbers on scoreboards but are not batters
NOT_NAMES = {
    "THIS", "OVER", "OVERS", "LAST", "WICKET", "BOUNDARIES", "FOURS", "SIXES", "SIX", "FOUR",
    "RUNS", "BALLS", "NEED", "FROM", "MORE", "TO", "WIN", "TARGET", "REQUIRED", "REQ", "CRR",
    "RRR", "RATE", "PARTNERSHIP", "P'SHIP", "TOSS", "LIVE", "PROJECTED", "SCORE", "EXTRAS",
    "INNINGS", "WON", "BY", "WICKETS", "DAY", "SESSION", "PACE", "SPEED", "KPH", "MPH",
}
_NAME = re.compile(r"[A-Za-z][A-Za-z.'\- ]*[A-Za-z]")
# A batter's score as OCR returns it: "14 12", "0 (2)", "0(5)", "41", "1*", '5" (8)', '0"*', "1()"
_BATTER_NUMBERS = re.compile(r"\d{1,3}\s*[*\"”]{0,2}\s*(?:\(?\s*\d{0,3}\s*\)?)?")
_STAR = re.compile(r"\*|(?<=\d)[\"”]")
GAP_HEIGHTS = 10.0         # the numbers start at most this many text heights right of the name
MIN_NAME_LETTERS = 3
SAME_NAME = 0.8            # OCR spellings this similar are the same batter ("KHUsHDIL" ~ "KHUSHDIL")


@dataclass(frozen=True)
class Batter:
    name: str              # as read, e.g. "AZAM KHAN"
    numbers: str           # runs and balls as read, spaces removed, e.g. "1412", "0(2)"
    on_strike: bool        # marked with "*"


@dataclass
class BallPlayer:
    """Who faced one ball. striker is None when it could not be told."""
    ball_index: int
    striker: str | None = None
    how: str = ""                                     # "asterisk", "numbers changed", "left the crease"
    batters: list[str] = field(default_factory=list)  # the two at the crease before the ball
    bowler: str | None = None
    bowler_how: str = ""      # "only bowler shown", "figures changed", "over in progress", "same over"

    def to_dict(self, ball: dict | None = None) -> dict:
        out = {"striker": self.striker, "how": self.how, "batters": list(self.batters),
               "bowler": self.bowler, "bowler_how": self.bowler_how}
        if ball is not None:
            out = {"ball_id": ball.get("ball_id"), "over": ball.get("over"), **out}
        return out


# ------------------------------------------------------ which pictures to read

BEFORE_BALL_SEC = 1.0      # the "before" picture is at least this long before the ball
AFTER_LAST_SEC = 12.0      # the picture after the last ball is at most this long after its score change
TRIES = 3                  # moments tried per gap: some scoreboards swap the names for other
TRY_SPACING_SEC = 4.0      # graphics now and then ("Commentators: ..."), so try a few, this far apart


def frame_choices(balls: Sequence[dict], seen: Sequence[float]) -> list[list[float]]:
    """When to take the pictures for ball_players(): one before each ball, one after the last.

    `balls` are balls.json dicts sorted by time; `seen` are the seconds when the
    score was readable (so the scoreboard, and the batters with it, was on screen).
    The picture before ball k is taken after ball k-1's score change and before
    ball k, as late as possible: the batters' numbers have had the most time to
    catch up with ball k-1 (they often change a few seconds after the score).
    Each entry lists up to TRIES moments, latest first, to try in that order until
    one shows both batters; empty when the scoreboard was hidden the whole gap.
    """
    seen = sorted(seen)
    choices: list[list[float]] = []
    previous = float("-inf")
    for ball in balls:
        limit = ball["estimated_ball_sec"] - BEFORE_BALL_SEC
        choices.append(_spread([t for t in seen if previous < t <= limit]))
        previous = ball["timestamp_sec"]
    if balls:
        choices.append(_spread([t for t in seen if previous < t <= previous + AFTER_LAST_SEC]))
    return choices


def _spread(times: list[float]) -> list[float]:
    """Up to TRIES of `times`, latest first, at least TRY_SPACING_SEC apart."""
    picked: list[float] = []
    for t in reversed(times):
        if len(picked) == TRIES:
            break
        if not picked or picked[-1] - t >= TRY_SPACING_SEC:
            picked.append(t)
    return picked


# ---------------------------------------------------------------- one picture

def batters_in(frame: FrameText) -> list[Batter] | None:
    """The two batters shown in one picture, or None if it does not show exactly two."""
    pieces = [p for p in frame.pieces if p.text.strip()]
    found: list[Batter] = []
    for piece in pieces:
        batter = _batter_from_piece(piece, pieces)
        if batter and not any(_same(batter.name, b.name) for b in found):
            found.append(batter)
    return found if len(found) == 2 else None


def _batter_from_piece(piece: TextPiece, pieces: Sequence[TextPiece]) -> Batter | None:
    text = piece.text.strip()
    # Name and numbers in one piece: "Rizwan 1* ()"
    m = re.fullmatch(r"(?P<name>[A-Za-z][A-Za-z.'\- ]*?)\s+(?P<num>\d.*)", text)
    if m and _is_name(m.group("name")) and _is_batter_numbers(m.group("num")):
        num = m.group("num")
        return Batter(m.group("name").strip(), _squash(num), bool(_STAR.search(num)))
    # Name piece, numbers in the next piece to the right on the same line
    if not _is_name(text.rstrip("*").strip()):
        return None
    right = [p for p in pieces if p is not piece and _right_of(piece, p)]
    if not right:
        return None
    nxt = min(right, key=lambda p: p.box[0])
    if not _is_batter_numbers(nxt.text) or _label_after(nxt, pieces):
        return None
    star = "*" in text or bool(_STAR.search(nxt.text))
    return Batter(text.rstrip("*").strip(), _squash(nxt.text), star)


def _label_after(numbers: TextPiece, pieces: Sequence[TextPiece]) -> bool:
    """True for "WEST INDIES | 19 | MORE RUNS": the number belongs to a label, not a batter."""
    x, _, w, h = numbers.box
    later = [p for p in pieces if p is not numbers and _same_line(numbers, p)
             and 0 <= p.box[0] - (x + w) <= 2 * h]
    if not later:
        return False
    words = min(later, key=lambda p: p.box[0]).text.upper().split()
    return bool(words) and words[0] in NOT_NAMES


def _is_name(text: str) -> bool:
    if not _NAME.fullmatch(text):
        return False
    words = text.upper().replace("-", " ").split()
    letters = sum(c.isalpha() for c in text)
    return letters >= MIN_NAME_LETTERS and not any(w in NOT_NAMES for w in words)


def _is_batter_numbers(text: str) -> bool:
    t = text.strip()
    # A bowler's figures ("0-0 (0.2)") or a score ("120-5") have a dash; overs have a dot
    if "-" in t or "." in t or "/" in t:
        return False
    return bool(_BATTER_NUMBERS.fullmatch(t))


def _squash(text: str) -> str:
    """Numbers for comparing: no spaces, star marks removed."""
    return re.sub(r"[\s*\"”]", "", text)


def _right_of(a: TextPiece, b: TextPiece) -> bool:
    """b starts just right of a on the same line. The boxes may touch or overlap a
    little: on PAK, "Willey" ends at x=1171 and "0-0 (0.1)" starts at 1170."""
    x, _, w, h = a.box
    return _same_line(a, b) and -0.5 * h <= b.box[0] - (x + w) <= GAP_HEIGHTS * h


def _same_line(a: TextPiece, b: TextPiece) -> bool:
    ay, ah, by, bh = a.box[1], a.box[3], b.box[1], b.box[3]
    return min(ay + ah, by + bh) - max(ay, by) >= 0.5 * min(ah, bh)


def _same(a: str, b: str) -> bool:
    return SequenceMatcher(None, a.upper(), b.upper()).ratio() >= SAME_NAME


# --------------------------------------------------------- one ball / the video

def who_faced(before: list[Batter] | None, after: list[Batter] | None, wicket: bool) -> tuple[str | None, str]:
    """The batter who faced the ball, and how that was decided."""
    if not before:
        return None, ""
    starred = [b for b in before if b.on_strike]
    if len(starred) == 1:
        return starred[0].name, "asterisk"
    if not after:
        return None, ""
    left = [b for b in before if not any(_same(b.name, a.name) for a in after)]
    if wicket and len(left) == 1:
        return left[0].name, "left the crease"
    changed = [b for b in before
               if any(_same(b.name, a.name) and a.numbers != b.numbers for a in after)]
    if len(changed) == 1:
        return changed[0].name, "numbers changed"
    if len(left) == 1 and not changed:          # out, but the wicket was not on the scoreboard yet
        return left[0].name, "left the crease"
    return None, ""


def ball_players(frames: Sequence[FrameText | None], wickets: Sequence[bool],
                 overs: Sequence[str | None] | None = None) -> list[BallPlayer]:
    """`frames[k]` is the picture just before ball k; `frames[-1]` the one after the last ball.

    So there is one more frame than balls; ball k is decided from frames k and k+1.
    `overs[k]` is ball k's over as balls.json gives it ("19.2", "2.0+"): balls of the
    same over share the bowler.
    """
    seen = [batters_in(f) if f is not None else None for f in frames]
    bowled = [bowlers_in(f) if f is not None else [] for f in frames]
    out = []
    for k, wicket in enumerate(wickets):
        before, after = seen[k], seen[k + 1] if k + 1 < len(seen) else None
        name, how = who_faced(before, after, wicket)
        player = BallPlayer(k, name, how, [b.name for b in before] if before else [])
        player.bowler, player.bowler_how = who_bowled(bowled[k], bowled[k + 1] if k + 1 < len(bowled) else [])
        out.append(player)
    if overs is not None:
        _same_over_bowler(out, overs)
    _tidy_names(out, [b.name for batters in seen if batters for b in batters],
                [b.name for found in bowled for b in found])
    return out


def _tidy_names(players: list[BallPlayer], batter_readings: list[str], bowler_readings: list[str]) -> None:
    """One spelling per player, written like a name: the most common reading,
    "AZAM KHAN" -> "Azam Khan", "KHUsHDIL" -> "Khushdil"."""
    batter = _spellings(batter_readings)
    bowler = _spellings(bowler_readings)
    for p in players:
        if p.striker:
            p.striker = batter.get(p.striker, _nice(p.striker))
        p.batters = [batter.get(n, _nice(n)) for n in p.batters]
        if p.bowler:
            p.bowler = bowler.get(p.bowler, _nice(p.bowler))


def _spellings(readings: list[str]) -> dict[str, str]:
    """Each reading -> the tidy common spelling of its group of almost-equal readings."""
    groups: list[list[str]] = []
    for name in readings:
        group = next((g for g in groups if _same(g[0], name)), None)
        (group.append(name) if group is not None else groups.append([name]))
    best = {}
    for g in groups:
        common = Counter(g).most_common(1)[0][0]
        for spelling in g:
            best[spelling] = _nice(common)
    return best


# --------------------------------------------------------------------- bowlers

# A bowler's figures: wickets-runs (overs). OCR may drop the dot: "0-1 (02)" for 0.2
_BOWLER_FIGURES = re.compile(r"(\d{1,2})\s*-\s*(\d{1,3})\s*\(\s*(\d{1,2}(?:\.\d)?)\s*\)")
MAX_BOWLER_WICKETS = 10


@dataclass(frozen=True)
class Bowler:
    name: str              # as read, e.g. "Willey", "JOSEPH"
    figures: str           # spaces removed, e.g. "0-1(0.2)"
    over_in_progress: bool  # the overs show a ball of an unfinished over: "0.2", "3.4"


def bowlers_in(frame: FrameText) -> list[Bowler]:
    """The bowlers shown in one picture (usually 0, 1 or 2)."""
    pieces = [p for p in frame.pieces if p.text.strip()]
    found: list[Bowler] = []
    for piece in pieces:
        bowler = _bowler_from_piece(piece, pieces)
        if bowler and not any(_same(bowler.name, b.name) for b in found):
            found.append(bowler)
    return found


def _bowler_from_piece(piece: TextPiece, pieces: Sequence[TextPiece]) -> Bowler | None:
    text = piece.text.strip()
    # Name and figures in one piece: "Willey 0-1 (0.3)", sometimes without the space
    m = re.fullmatch(r"(?P<name>[A-Za-z][A-Za-z.'\- ]*?)\s*(?P<fig>\d.*)", text)
    if m and _is_name(m.group("name").strip()):
        return _bowler(m.group("name").strip(), m.group("fig"))
    if not _is_name(text):
        return None
    # Name piece, figures in the nearest piece to its right on the same line
    right = [p for p in pieces if p is not piece and _right_of(piece, p)]
    if not right:
        return None
    return _bowler(text, min(right, key=lambda p: p.box[0]).text)


def _bowler(name: str, figures: str) -> Bowler | None:
    m = _BOWLER_FIGURES.fullmatch(figures.strip())
    if not m or int(m.group(1)) > MAX_BOWLER_WICKETS:
        return None
    overs = m.group(3)
    in_progress = "." in overs and overs.split(".")[1] in "12345"
    return Bowler(name, re.sub(r"\s", "", figures), in_progress)


def who_bowled(before: list[Bowler], after: list[Bowler]) -> tuple[str | None, str]:
    """The bowler of the ball, and how that was decided."""
    if len(before) == 1:
        return before[0].name, "only bowler shown"
    if not before:
        return None, ""
    changed = [b for b in before
               if any(_same(b.name, a.name) and a.figures != b.figures for a in after)]
    if len(changed) == 1:
        return changed[0].name, "figures changed"
    in_progress = [b for b in before if b.over_in_progress]
    if len(in_progress) == 1:
        return in_progress[0].name, "over in progress"
    return None, ""


def over_of(over: str | None) -> int | None:
    """Which over a ball belongs to: "19.2" -> 19, "2.0+" -> 1 (the 6th ball of over 1), "19.6" -> 19."""
    m = re.match(r"(\d+)\.(\d)", over or "")
    if not m:
        return None
    whole, ball = int(m.group(1)), int(m.group(2))
    return whole if ball > 0 else whole - 1


def _same_over_bowler(players: list[BallPlayer], overs: Sequence[str | None]) -> None:
    """One bowler bowls a whole over: fill balls without a bowler from the others of that over
    (only when the over has exactly one bowler name, so a misread never spreads)."""
    by_over: dict[int, set[str]] = {}
    for p, over in zip(players, overs):
        key = over_of(over)
        if key is not None and p.bowler:
            by_over.setdefault(key, set()).add(p.bowler)
    for p, over in zip(players, overs):
        names = by_over.get(over_of(over), set())
        if not p.bowler and len(names) == 1:
            p.bowler, p.bowler_how = next(iter(names)), "same over"


def _nice(name: str) -> str:
    letters = [c for c in name if c.isalpha()]
    upper = sum(c.isupper() for c in letters)
    if letters and upper >= 0.6 * len(letters):     # mostly capitals: "AZAM KHAN", "KHUsHDIL"
        return " ".join(w.capitalize() for w in name.split())
    return name.strip()
