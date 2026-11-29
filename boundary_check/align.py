"""Attach score events to deliveries (spec section 6.7).

Every change in the overs counter is one legal ball. Each score event is
matched to the closest ball in time. A score event with no ball nearby came
from an extra (wide or no-ball), which does not move the overs counter, so it
becomes a delivery row of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from .classify import LABEL_STRENGTH, NO_BOUNDARY, ScoreEvent
from .parse import Overs
from .stabilizer import Change


@dataclass(frozen=True)
class BallTick:
    ts: float
    innings: int
    over: Overs
    flags: tuple[str, ...] = ()


@dataclass
class BallRow:
    ball_id: int
    innings: int
    over: str
    is_extra_delivery: bool
    timestamp_sec: float
    score_before: str | None
    score_after: str | None
    runs_delta: int
    wickets_delta: int
    label: str
    confidence: float
    flags: list[str] = field(default_factory=list)
    notes: str = ""


def tick_from_change(change: Change[Overs]) -> BallTick:
    return BallTick(ts=change.ts, innings=change.innings, over=change.after, flags=change.flags)


def align(events: list[ScoreEvent], ticks: list[BallTick] | None,
          tolerance_seconds: float, initial_over: Overs | None = None,
          initial_innings: int = 1) -> list[BallRow]:
    """Build one row per delivery, sorted by time and numbered from 1.

    ticks=None means the broadcaster has no overs box: every score event
    becomes its own row and dot balls cannot be listed.
    `initial_over` is the overs value at the start of the video (in innings
    `initial_innings`), used to name an extra bowled before the first tick.
    """
    events = sorted(events, key=lambda e: e.ts)

    if ticks is None:
        rows = [_row_from_events([e], over="", ts=e.ts, is_extra=False, tick_flags=())
                for e in events]
        return _number(rows)

    ticks = sorted(ticks, key=lambda t: t.ts)
    attached: list[list[ScoreEvent]] = [[] for _ in ticks]
    extras: list[ScoreEvent] = []

    for event in events:
        # Prefer a ball that has no score change yet. Only if every nearby
        # ball is taken, merge into one: two quick updates within seconds are
        # one delivery shown in two steps, not two deliveries.
        index = _nearest_tick(event, ticks, attached, tolerance_seconds, want_free=True)
        if index is None:
            index = _nearest_tick(event, ticks, attached, tolerance_seconds, want_free=False)
        if index is None:
            extras.append(event)
        else:
            attached[index].append(event)

    rows = []
    for tick, tick_events in zip(ticks, attached):
        if tick_events:
            rows.append(_row_from_events(tick_events, over=str(tick.over), ts=tick.ts,
                                         is_extra=False, tick_flags=tick.flags))
        else:
            rows.append(_dot_ball_row(tick))
    for event in extras:
        over = _over_before(event, ticks, initial_over, initial_innings) + "+"
        rows.append(_row_from_events([event], over=over, ts=event.ts, is_extra=True, tick_flags=()))

    rows.sort(key=lambda r: r.timestamp_sec)
    return _number(rows)


def _nearest_tick(event: ScoreEvent, ticks: list[BallTick], attached: list[list[ScoreEvent]],
                  tolerance: float, want_free: bool) -> int | None:
    best_index, best_distance = None, None
    for i, tick in enumerate(ticks):
        if tick.innings != event.innings:
            continue
        is_free = not attached[i]
        if is_free != want_free:
            continue
        distance = abs(event.ts - tick.ts)
        if distance <= tolerance and (best_distance is None or distance < best_distance):
            best_index, best_distance = i, distance
    return best_index


def _over_before(event: ScoreEvent, ticks: list[BallTick], initial_over: Overs | None,
                 initial_innings: int) -> str:
    """The last legal ball bowled before this extra, e.g. '16.3' -> row '16.3+'."""
    earlier = [t for t in ticks if t.ts <= event.ts and t.innings == event.innings]
    if earlier:
        return str(earlier[-1].over)
    if event.innings == initial_innings and initial_over is not None:
        return str(initial_over)
    return "0.0"  # first ball of a later innings


def _dot_ball_row(tick: BallTick) -> BallRow:
    # No score change on this ball. The score itself is not known from the
    # tick alone, so it is left empty.
    return BallRow(
        ball_id=0, innings=tick.innings, over=str(tick.over), is_extra_delivery=False,
        timestamp_sec=tick.ts, score_before=None, score_after=None,
        runs_delta=0, wickets_delta=0, label=NO_BOUNDARY, confidence=1.0,
        flags=list(tick.flags),
    )


def _row_from_events(events: list[ScoreEvent], over: str, ts: float, is_extra: bool,
                     tick_flags: tuple[str, ...]) -> BallRow:
    flags = list(tick_flags)
    for event in events:
        flags.extend(event.flags)
    notes = ""
    if len(events) > 1:
        flags.append("merged_events")
        notes = "; ".join(f"{e.before}->{e.after} {e.label}" for e in events)

    return BallRow(
        ball_id=0,
        innings=events[0].innings,
        over=over,
        is_extra_delivery=is_extra,
        timestamp_sec=ts,
        score_before=str(events[0].before),
        score_after=str(events[-1].after),
        runs_delta=sum(e.runs_delta for e in events),
        wickets_delta=sum(e.wickets_delta for e in events),
        label=max((e.label for e in events), key=LABEL_STRENGTH.__getitem__),
        confidence=mean(e.confidence for e in events),
        flags=list(dict.fromkeys(flags)),  # drop duplicates, keep order
        notes=notes,
    )


def _number(rows: list[BallRow]) -> list[BallRow]:
    for i, row in enumerate(rows, start=1):
        row.ball_id = i
    return rows
