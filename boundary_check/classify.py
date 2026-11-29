"""Turn an accepted score change into a label (spec section 1, classification rule)."""

from __future__ import annotations

from dataclasses import dataclass

from .parse import Score
from .stabilizer import Change

SIX = "SIX"
FOUR = "FOUR"
NO_BOUNDARY = "NO BOUNDARY"

# Used when several labels compete for one ball: the stronger one wins.
LABEL_STRENGTH = {NO_BOUNDARY: 0, FOUR: 1, SIX: 2}


@dataclass(frozen=True)
class ScoreEvent:
    ts: float
    innings: int
    before: Score
    after: Score
    runs_delta: int
    wickets_delta: int
    label: str
    confidence: float
    flags: tuple[str, ...] = ()
    before_last_seen: float | None = None   # last time the old score was on screen


def classify_delta(runs_delta: int, wickets_delta: int) -> tuple[str, tuple[str, ...]]:
    """Return (label, flags) for one score change."""
    # A wicket on the same change means it was not a clean boundary
    # (e.g. caught on the rope after a run, or a run-out off an overthrow).
    if wickets_delta >= 1:
        return NO_BOUNDARY, ("wicket",)
    if runs_delta == 6:
        return SIX, ()
    if runs_delta == 7:  # six off a no-ball: 1 extra + 6
        return SIX, ()
    if runs_delta == 4:
        return FOUR, ()
    if runs_delta == 5:  # 5 wides, or a four off a no-ball: cannot tell which
        return NO_BOUNDARY, ("ambiguous_5",)
    return NO_BOUNDARY, ()


def classify_change(change: Change[Score]) -> ScoreEvent:
    runs_delta = change.after.runs - change.before.runs
    wickets_delta = change.after.wickets - change.before.wickets
    label, delta_flags = classify_delta(runs_delta, wickets_delta)

    # After a long unreadable gap the jump may cover several balls, so it
    # cannot be called a boundary even if the numbers happen to fit.
    if "gap" in change.flags:
        label = NO_BOUNDARY

    return ScoreEvent(
        ts=change.ts,
        innings=change.innings,
        before=change.before,
        after=change.after,
        runs_delta=runs_delta,
        wickets_delta=wickets_delta,
        label=label,
        confidence=change.confidence,
        flags=change.flags + delta_flags,
        before_last_seen=change.before_last_seen,
    )
