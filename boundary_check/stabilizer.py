"""Turn noisy per-second readings into a clean list of changes (spec section 6.6).

One Stabilizer tracks one value (the score, or the overs). A new value is only
accepted after `min_consistent_readings` identical readings in a row, and only
if it is a believable step from the current value. This filters out OCR
flicker, and it handles replays for free: during a replay the overlay is either
hidden (reading None) or unchanged, so nothing new is ever confirmed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from statistics import mean
from typing import Any, Callable, Generic, TypeVar

from .config import Settings
from .parse import Overs, Score

T = TypeVar("T")

# A new innings starts from a low score. The first confirmed score of the new
# innings is usually 0-0, but allow a few runs in case the overlay was hidden
# for the first ball or two. This is a guess; tune it on real footage.
INNINGS_RESET_MAX_RUNS = 20


class Verdict(Enum):
    ACCEPT = "accept"
    ACCEPT_GAP = "accept_gap"    # accepted, but balls may have been missed
    # Accepted, and the one ball in between was certainly bowled but never
    # read (the end of an over): the change is flagged "inferred_ball".
    ACCEPT_INFERRED = "accept_inferred"
    # Accepted after a long unreadable gap, and the few balls in between are
    # added as inferred (flags "gap" and "inferred_ball").
    ACCEPT_GAP_INFERRED = "accept_gap_inferred"
    NEW_INNINGS = "new_innings"  # reset the baseline, emit no event
    REJECT = "reject"            # treat as an OCR error, keep the old value

# Flag set on a Change for each verdict that accepts with a remark
_VERDICT_FLAGS = {Verdict.ACCEPT_GAP: ("gap",), Verdict.ACCEPT_INFERRED: ("inferred_ball",),
                  Verdict.ACCEPT_GAP_INFERRED: ("gap", "inferred_ball")}

# At most this many balls are added between two overs readings (one over).
# A bigger jump (e.g. an ad break) is only flagged "gap": too much is unknown.
MAX_INFERRED_BALLS = 5


# validate(before, after, long_gap, context) -> Verdict
# `context` is the latest reading of the *other* stabiliser (overs for the
# score, score for the overs). It is used only to confirm an innings change.
Validator = Callable[[Any, Any, bool, Any], Verdict]


@dataclass(frozen=True)
class Change(Generic[T]):
    ts: float          # when the new value was FIRST seen, not when it was confirmed
    before: T
    after: T
    innings: int
    confidence: float  # mean OCR confidence of the readings that confirmed it
    flags: tuple[str, ...] = ()
    # The last time the OLD value was still on screen. The ball that caused
    # this change happened around then: scoreboards update a few seconds after
    # the ball, and broadcasts cut to a replay (hiding the scoreboard) right
    # after a big shot.
    before_last_seen: float | None = None


@dataclass(frozen=True)
class Correction(Generic[T]):
    """The stable value was replaced because it was itself a misread."""
    ts: float
    before: T
    after: T


class Stabilizer(Generic[T]):
    def __init__(self, validate: Validator, min_consistent_readings: int = 2,
                 long_gap_seconds: float = 60.0, first_innings: int = 1,
                 correction_seconds: float = 10.0,
                 correction_is_progress: Callable[[T, T], bool] | None = None) -> None:
        if min_consistent_readings < 1:
            raise ValueError("min_consistent_readings must be >= 1")
        self._validate = validate
        self._needed = min_consistent_readings
        self._long_gap = long_gap_seconds
        # Self-correction: if one rejected value keeps being read for this long
        # while the stable value never appears, the stable value was wrong.
        self._correction_seconds = correction_seconds
        # Some corrections are not a misread being fixed but real progress
        # that was missed (overs 1.3 -> 1.5: ball 1.4 was never read). Those
        # are reported as a Change flagged "inferred_ball" instead of silently.
        self._correction_is_progress = correction_is_progress

        self.stable_value: T | None = None
        # When the very first value was first seen (the start of the video)
        self.first_seen_ts: float | None = None
        # The innings the video starts in (2 for a video of the chase only).
        self.innings = first_innings
        # Last time the stable value was seen on screen (or accepted). A long
        # silence since then means the overlay was unreadable and balls may
        # have been missed, so a big jump is believable.
        self.last_accept_ts: float | None = None
        self.corrections: list[Correction[T]] = []
        self._rejected_value: T | None = None
        self._rejected_since: float | None = None
        self._clear_candidate()

    def update(self, ts: float, value: T | None, confidence: float = 1.0,
               context: Any = None) -> Change[T] | None:
        """Feed one reading. Returns a Change when a new value is accepted."""
        # 1. No overlay, a replay, or unreadable text. Keep the candidate:
        #    one missed frame should not break a run of matching readings.
        if value is None:
            return None

        # 2. Same as the current value: any half-built candidate was a flicker,
        #    and the stable value is real, so nothing needs correcting.
        if value == self.stable_value:
            self._clear_candidate()
            self._clear_rejected()
            self.last_accept_ts = ts
            return None

        # 3. Count identical readings in a row.
        if value == self._candidate:
            self._count += 1
            self._confidences.append(confidence)
        else:
            self._candidate = value
            self._count = 1
            self._first_ts = ts
            self._confidences = [confidence]

        if self._count < self._needed:
            return None

        # 4. Confirmed. The very first value only sets the baseline.
        if self.stable_value is None:
            self.first_seen_ts = self._first_ts
            self._accept(ts)
            return None

        long_gap = (self._first_ts - self.last_accept_ts) > self._long_gap
        verdict = self._validate(self.stable_value, self._candidate, long_gap, context)

        if verdict is Verdict.REJECT:
            if self._should_correct(ts):
                if (self._correction_is_progress is not None
                        and self._correction_is_progress(self.stable_value, self._candidate)):
                    # Missed progress, not a misread: report it like an
                    # accepted change, first seen when the value appeared.
                    change = Change(
                        ts=self._rejected_since, before=self.stable_value, after=self._candidate,
                        innings=self.innings, confidence=mean(self._confidences),
                        flags=("inferred_ball",), before_last_seen=self.last_accept_ts)
                    self._accept(ts)
                    return change
                # No event: how the score really got from the wrong value to
                # this one is unknown, so it can never become a boundary.
                self.corrections.append(Correction(ts, self.stable_value, self._candidate))
                self._accept(ts)
            else:
                self._clear_candidate()
            return None
        if verdict is Verdict.NEW_INNINGS:
            self.innings += 1
            self._accept(ts)
            return None

        change = Change(
            ts=self._first_ts,
            before=self.stable_value,
            after=self._candidate,
            innings=self.innings,
            confidence=mean(self._confidences),
            flags=_VERDICT_FLAGS.get(verdict, ()),
            # Read before _accept() overwrites it with the new value's time.
            before_last_seen=self.last_accept_ts,
        )
        self._accept(ts)
        return change

    def _should_correct(self, ts: float) -> bool:
        """Is the stable value itself the mistake?

        Yes if the same rejected value has been read for `correction_seconds`
        and the stable value has not been seen since that value appeared.
        Example from the sample video: the scorebar sliding in at the start
        was misread as "4-6" (accepted), and the real "137-6" was then
        rejected as an impossible +133 jump, again and again.
        """
        if self._correction_seconds <= 0:
            return False
        if self._candidate != self._rejected_value:
            self._rejected_value = self._candidate
            self._rejected_since = self._first_ts
        return (ts - self._rejected_since >= self._correction_seconds
                and self.last_accept_ts < self._rejected_since)

    def _clear_rejected(self) -> None:
        self._rejected_value = None
        self._rejected_since = None

    def _accept(self, ts: float) -> None:
        self.stable_value = self._candidate
        self.last_accept_ts = ts
        self._clear_rejected()
        self._clear_candidate()

    def _clear_candidate(self) -> None:
        self._candidate: T | None = None
        self._count = 0
        self._first_ts: float | None = None
        self._confidences: list[float] = []


# ---------------------------------------------------------------- validators

def score_validator(max_run_jump: int) -> Validator:
    def validate(before: Score, after: Score, long_gap: bool,
                 overs_reading: Overs | None) -> Verdict:
        if _is_new_innings_score(before, after, overs_reading):
            return Verdict.NEW_INNINGS
        if after.runs < before.runs or after.wickets < before.wickets:
            return Verdict.REJECT
        if after.runs - before.runs > max_run_jump:
            return Verdict.ACCEPT_GAP if long_gap else Verdict.REJECT
        return Verdict.ACCEPT

    return validate


def overs_validator() -> Validator:
    def validate(before: Overs, after: Overs, long_gap: bool,
                 score_reading: Score | None) -> Verdict:
        if after.balls < before.balls:
            if after.over == 0 and _is_new_innings_start(score_reading):
                return Verdict.NEW_INNINGS
            return Verdict.REJECT
        # Normal step is exactly one legal ball (x.5 -> x+1.0 is also +1 ball).
        step = after.balls - before.balls
        if step == 1:
            return Verdict.ACCEPT
        # x.5 -> (x+1).1: the end-of-over ball in between was not read. Some
        # scoreboards show a completed over as a lone digit ("2"), which OCR
        # often cannot find (the WI vs IND test video). That ball was
        # certainly bowled, so the step is believable; the ball is added as
        # "inferred" (see align.ticks_from_change).
        if step == 2 and before.ball == 5 and after.ball == 1:
            return Verdict.ACCEPT_INFERRED
        if not long_gap:
            return Verdict.REJECT
        # After a long unreadable gap (e.g. 0.5 -> 1.2 in WI vs IND), the
        # balls in between were certainly bowled: add them if only a few.
        return Verdict.ACCEPT_GAP_INFERRED if _is_progress(before, after) else Verdict.ACCEPT_GAP

    return validate


def _is_progress(before: Overs, after: Overs) -> bool:
    """A forward jump of 2 to MAX_INFERRED_BALLS + 1 balls: some balls were
    bowled but not read. Balls cannot be skipped, so they certainly happened."""
    return 2 <= after.balls - before.balls <= MAX_INFERRED_BALLS + 1


def _is_new_innings_score(before: Score, after: Score, overs_reading: Overs | None) -> bool:
    # The overs check stops an OCR misread like "14-0" for "145-0" from
    # looking like a new innings. Without an overs box it is skipped.
    return (
        after.runs < before.runs
        and _is_new_innings_start(after)
        and (overs_reading is None or overs_reading.over == 0)
    )


def _is_new_innings_start(score: Score | None) -> bool:
    # No score reading at all: trust the overs on their own.
    if score is None:
        return True
    return score.wickets == 0 and score.runs <= INNINGS_RESET_MAX_RUNS


# ------------------------------------------------------------------ factories

def make_score_stabilizer(settings: Settings, first_innings: int = 1) -> Stabilizer[Score]:
    return Stabilizer(score_validator(settings.max_run_jump), settings.min_consistent_readings,
                      settings.long_gap_seconds, first_innings, settings.correction_seconds)


def make_overs_stabilizer(settings: Settings, first_innings: int = 1) -> Stabilizer[Overs]:
    # A correction that moves the overs forward by a few balls (1.3 -> 1.5,
    # 1.4 never read) is missed progress, so it adds the balls in between.
    return Stabilizer(overs_validator(), settings.min_consistent_readings,
                      settings.long_gap_seconds, first_innings, settings.correction_seconds,
                      correction_is_progress=_is_progress)
