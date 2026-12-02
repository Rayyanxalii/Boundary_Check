"""Who faced each ball: the batters' names from the scoreboard.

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
    # The numbers exactly as read, e.g. "14 12" or "0 (2)": the space or bracket
    # tells where the runs end and the balls start (see score_options())
    raw: str = field(default="", compare=False)


@dataclass
class BallPlayer:
    """Who faced one ball. striker is None when it could not be told."""
    ball_index: int
    striker: str | None = None
    how: str = ""                                     # "asterisk", "numbers changed", "left the crease"
    batters: list[str] = field(default_factory=list)  # the two at the crease before the ball
    # The striker's score after this ball (on a wicket: the final score). None
    # unless it agrees exactly with the ball's runs (see striker_score())
    runs: int | None = None
    balls: int | None = None

    def to_dict(self, ball: dict | None = None) -> dict:
        out = {"striker": self.striker, "how": self.how, "batters": list(self.batters),
               "runs": self.runs, "balls": self.balls}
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
        return Batter(m.group("name").strip(), _squash(num), bool(_STAR.search(num)), num.strip())
    # Name piece, numbers in the next piece to the right on the same line
    if not _is_name(text.rstrip("*").strip()):
        return None
    x, y, w, h = piece.box
    right = [p for p in pieces if p is not piece and _same_line(piece, p)
             and 0 <= p.box[0] - (x + w) <= GAP_HEIGHTS * h]
    if not right:
        return None
    nxt = min(right, key=lambda p: p.box[0])
    if not _is_batter_numbers(nxt.text) or _label_after(nxt, pieces):
        return None
    star = "*" in text or bool(_STAR.search(nxt.text))
    return Batter(text.rstrip("*").strip(), _squash(nxt.text), star, nxt.text.strip())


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
                 bat_runs: Sequence[int | None] | None = None) -> list[BallPlayer]:
    """`frames[k]` is the picture just before ball k; `frames[-1]` the one after the last ball.

    So there is one more frame than balls; ball k is decided from frames k and k+1.
    `bat_runs[k]` are the runs the batter scored off ball k (see runs_off_bat());
    without them no scores are given.
    """
    seen = [batters_in(f) if f is not None else None for f in frames]
    out = []
    for k, wicket in enumerate(wickets):
        before, after = seen[k], seen[k + 1] if k + 1 < len(seen) else None
        name, how = who_faced(before, after, wicket)
        player = BallPlayer(k, name, how, [b.name for b in before] if before else [])
        if name is not None and bat_runs is not None:
            was = next(b for b in before if b.name == name)
            now = next((a for a in after or [] if _same(a.name, name)), None)
            score = striker_score(was, now, bat_runs[k])
            if score is not None:
                player.runs, player.balls = score
        out.append(player)
    _tidy_names(out, [b for batters in seen if batters for b in batters])
    return out


# ------------------------------------------------------ the striker's score

MAX_BALLS = 400            # more than any batter faces in one innings


def runs_off_bat(ball: dict) -> int | None:
    """Runs the batter scored off this ball (balls.json dict), or None if not known.

    A legal ball: all its runs (byes would be wrong here, but then the batter's
    numbers do not match and no score is given). A boundary off a no-ball: the
    runs minus the 1 for the no-ball. Any other extra: None (a wide is not faced).
    """
    runs = ball.get("runs_delta")
    if runs is None:
        return None
    if ball.get("is_extra_delivery"):
        return runs - 1 if ball.get("label") in ("SIX", "FOUR") else None
    return runs


def score_options(raw: str) -> list[tuple[int, int]]:
    """Every (runs, balls) a batter's number text can mean.

    "14 12", "0 (2)", '5" (8)' are clear: one answer. Stuck digits are not:
    "1313" may be 1 off 313 or 13 off 13 (131 off 3 is impossible: at most 6 a
    ball), so all possible splits are returned and striker_score() picks the
    one that fits the ball.
    """
    text = re.sub(r"[*\"”]", "", raw).strip()
    m = (re.fullmatch(r"(\d{1,3})\s*\(\s*(\d{1,3})\s*\)", text)
         or re.fullmatch(r"(\d{1,3})\s+(\d{1,3})", text))
    if m:
        runs, balls = int(m.group(1)), int(m.group(2))
        return [(runs, balls)] if _possible(runs, balls) else []
    if not text.isdigit():
        return []                       # "1()": the balls could not be read
    options = []
    for cut in range(1, len(text)):
        runs, balls = text[:cut], text[cut:]
        if (len(runs) > 1 and runs[0] == "0") or (len(balls) > 1 and balls[0] == "0"):
            continue                    # a number never starts with 0
        if _possible(int(runs), int(balls)):
            options.append((int(runs), int(balls)))
    return options


def _possible(runs: int, balls: int) -> bool:
    return balls <= MAX_BALLS and runs <= 6 * balls


def striker_score(before: Batter, after: Batter | None, bat_runs: int | None) -> tuple[int, int] | None:
    """The striker's (runs, balls) after the ball, only when it agrees with the ball.

    Exactly one way of reading the numbers before and after must fit: runs up by
    `bat_runs`, balls up by 1. A batter who is out and gone from the picture after
    keeps the score before, plus this ball. Anything unsure gives None, so a wrong
    score never reaches the commentary.
    """
    if bat_runs is None:
        return None
    was = score_options(before.raw)
    if after is not None:
        fits = {(r, b) for r, b in score_options(after.raw)
                for r0, b0 in was if r - r0 == bat_runs and b - b0 == 1}
    else:
        fits = {(r0 + bat_runs, b0 + 1) for r0, b0 in was}
    return fits.pop() if len(fits) == 1 else None


def _tidy_names(players: list[BallPlayer], every_reading: list[Batter]) -> None:
    """One spelling per batter, written like a name: the most common reading,
    "AZAM KHAN" -> "Azam Khan", "KHUsHDIL" -> "Khushdil"."""
    groups: list[list[str]] = []
    for b in every_reading:
        group = next((g for g in groups if _same(g[0], b.name)), None)
        (group.append(b.name) if group is not None else groups.append([b.name]))
    best = {}
    for g in groups:
        common = Counter(g).most_common(1)[0][0]
        for spelling in g:
            best[spelling] = _nice(common)
    for p in players:
        if p.striker:
            p.striker = best.get(p.striker, _nice(p.striker))
        p.batters = [best.get(n, _nice(n)) for n in p.batters]


def _nice(name: str) -> str:
    letters = [c for c in name if c.isalpha()]
    upper = sum(c.isupper() for c in letters)
    if letters and upper >= 0.6 * len(letters):     # mostly capitals: "AZAM KHAN", "KHUsHDIL"
        return " ".join(w.capitalize() for w in name.split())
    return name.strip()
