"""Turn raw OCR text into score and overs values (spec section 6.5).

Rule: anything that does not clearly parse returns None. Never guess, because a
guessed value can create a false boundary later in the pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_RUNS = 500
MAX_WICKETS = 10

# Letters OCR often reads in place of digits. They only matter when the OCR
# allowlist is off, but cleaning them costs nothing.
_CONFUSIONS = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8"})
# Brackets carry no meaning in a score or overs ("(16.4)" is just 16.4).
_BRACKETS = str.maketrans("", "", "()[]")
_WHITESPACE = re.compile(r"\s+")
_OVERS = re.compile(r"(\d{1,2})\.(\d)")
_BARE_OVERS = re.compile(r"\d{1,2}")
# Some scoreboards add the total: "2.4 /20" (2.4 of 20 overs), "1 /20" after a
# completed over, or "2.4 20" when OCR loses the slash. Only the first part
# counts. Without the slash, it is only stripped after a decimal number, so a
# plain "20" is never cut.
_TOTAL_WITH_SLASH = re.compile(r"^(.*?)\s*/\s*\d{0,3}\s*$")   # also a lone "/" sliver
_TOTAL_NO_SLASH = re.compile(r"^(.*?\d\.\d)\s+\d{2,3}\s*$")
# OCR often loses the small decimal point: "24" for 2.4, "105" for 10.5.
_DOT_LOST = re.compile(r"(\d{1,2})([0-5])")


@dataclass(frozen=True)
class Score:
    runs: int
    wickets: int

    def __str__(self) -> str:
        # Output always uses runs-wickets, whatever the broadcaster shows
        return f"{self.runs}-{self.wickets}"


@dataclass(frozen=True)
class Overs:
    over: int  # completed overs
    ball: int  # balls into the current over, 0..5

    @property
    def balls(self) -> int:
        """Total legal balls bowled. Makes 'one ball later' a simple +1."""
        return self.over * 6 + self.ball

    def __str__(self) -> str:
        return f"{self.over}.{self.ball}"


def clean_text(text: str) -> str:
    """Remove whitespace and brackets, and map look-alike letters to digits."""
    return _WHITESPACE.sub("", text).translate(_CONFUSIONS).translate(_BRACKETS)


def parse_score(text: str | None, score_format: str = "runs_first",
                separators: str = "-/") -> Score | None:
    """Parse '145-3' (runs_first) or '3/145' (wickets_first) into a Score.

    A bare number such as '187' (some overlays show this when all out) returns
    None on purpose, so it can never create a false event.
    """
    if not text:
        return None
    sep = "[" + re.escape(separators) + "]"
    if score_format == "runs_first":
        match = re.fullmatch(rf"(\d{{1,3}}){sep}(\d{{1,2}})", clean_text(text))
        if not match:
            return None
        runs, wickets = int(match.group(1)), int(match.group(2))
    elif score_format == "wickets_first":
        match = re.fullmatch(rf"(\d{{1,2}}){sep}(\d{{1,3}})", clean_text(text))
        if not match:
            return None
        wickets, runs = int(match.group(1)), int(match.group(2))
    else:
        raise ValueError(f"Unknown score_format: {score_format!r}")

    if not (0 <= runs <= MAX_RUNS and 0 <= wickets <= MAX_WICKETS):
        return None
    return Score(runs, wickets)


def parse_overs(text: str | None, previous: Overs | None = None) -> Overs | None:
    """Parse '16.4' into Overs(16, 4).

    Some overlays show a completed over as a bare '17' instead of '17.0'. A
    bare number could also be '17.3' with the '.3' lost by OCR, so it is
    accepted as 17.0 only when that is believable:
    - the previous value was 16.5 (17.0 is the very next ball),
    - the previous value was already 17.0 (nothing changed; this can never
      create a ball that did not happen), or
    - there is no previous value yet (the start of the video). Without this,
      a video that starts on '19' would only get its starting point at 19.1,
      and the first ball's score change would have no ball to attach to.
    """
    if not text:
        return None
    total = _TOTAL_WITH_SLASH.match(text) or _TOTAL_NO_SLASH.match(text)
    cleaned = clean_text(total.group(1) if total else text)

    match = _OVERS.fullmatch(cleaned)
    if match:
        over, ball = int(match.group(1)), int(match.group(2))
        return Overs(over, ball) if ball <= 5 else None

    # "02" is never 2 overs (no leading zeros): it is 0.2 with the dot lost.
    if _BARE_OVERS.fullmatch(cleaned) and not (len(cleaned) == 2 and cleaned[0] == "0"):
        over = int(cleaned)
        if previous is None or previous in (Overs(over - 1, 5), Overs(over, 0)):
            return Overs(over, 0)

    return _dot_lost(cleaned, previous)


def _dot_lost(cleaned: str, previous: Overs | None) -> Overs | None:
    """'24' read where the screen shows 2.4 (OCR dropped the decimal point).

    Accepted only when believable, like a bare number: the same ball as the
    last trusted value or the very next one (2.3 or 2.4 before '24'). With no
    previous value, only a leading zero is accepted ('02' can only be 0.2:
    overs are never written '02').
    """
    match = _DOT_LOST.fullmatch(cleaned)
    if not match:
        return None
    candidate = Overs(int(match.group(1)), int(match.group(2)))
    if previous is None:
        return candidate if cleaned.startswith("0") else None
    return candidate if candidate.balls - previous.balls in (0, 1) else None


def parse_scorebar(text: str | None, score_format: str = "runs_first", separators: str = "-/",
                   previous: Overs | None = None) -> tuple[Score | None, Overs | None]:
    """Parse score and overs written together, e.g. '137-6 19.2' or '3/145 (16.4)'.

    Some scoreboards put both in one piece of text, so one box (and one OCR
    run) holds both. Returns (score, overs); either can be None. A text whose
    score part does not parse gives (None, None), so junk such as '6 19.2'
    (a box that caught only the end of a score) is never half-read.
    """
    if not text:
        return None, None
    t = text.translate(_CONFUSIONS).translate(_BRACKETS)
    # Spaces next to a separator or decimal point are OCR gaps inside one
    # number ("137 - 6", "19 .2"), not the break between score and overs.
    t = re.sub(rf"\s*([{re.escape(separators)}.])\s*", r"\1", t)
    t = _WHITESPACE.sub(" ", t).strip()

    if " " in t:
        score_part, _, overs_part = t.rpartition(" ")
        score = parse_score(score_part, score_format, separators)
        return (score, parse_overs(overs_part, previous)) if score else (None, None)

    score = parse_score(t, score_format, separators)
    if score is not None:
        return score, None          # only the score is shown (or the overs were lost)
    if score_format == "runs_first":
        return _split_glued(t, separators, previous)
    return None, None


def _split_glued(t: str, separators: str, previous: Overs | None) -> tuple[Score | None, Overs | None]:
    """'137-619.2' (the space lost): the wickets are one digit, or 10.

    Every way of splitting is tried; only a single valid split is accepted.
    """
    match = re.fullmatch(rf"(\d{{1,3}})([{re.escape(separators)}])(\d[\d.]*)", t)
    if not match:
        return None, None
    runs_text, sep, rest = match.groups()
    splits = []
    for k in (1, 2):
        score = parse_score(runs_text + sep + rest[:k], "runs_first", separators)
        overs = parse_overs(rest[k:], previous) if len(rest) > k else None
        if score and overs:
            splits.append((score, overs))
    return splits[0] if len(splits) == 1 else (None, None)
