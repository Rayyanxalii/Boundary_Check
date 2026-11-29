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
    before_last_seen: float | None = None   # last time the previous overs value was on screen


@dataclass
class BallRow:
    ball_id: int
    innings: int
    over: str
    is_extra_delivery: bool
    # When the scoreboard first SHOWED this ball's result. The ball itself
    # happened before this, sometimes well before (e.g. during a replay).
    timestamp_sec: float
    score_before: str | None
    score_after: str | None
    runs_delta: int
    wickets_delta: int
    label: str
    confidence: float
    flags: list[str] = field(default_factory=list)
    notes: str = ""
    # Best guess of when the ball happened: the last moment the scoreboard
    # still showed the old score/overs. Always within the window below.
    estimated_ball_sec: float = 0.0
    # The ball happened after this (when the previous ball's result appeared)
    # and before timestamp_sec.
    window_start_sec: float = 0.0
    _old_last_seen: float | None = field(default=None, repr=False)


def tick_from_change(change: Change[Overs]) -> BallTick:
    return BallTick(ts=change.ts, innings=change.innings, over=change.after, flags=change.flags,
                    before_last_seen=change.before_last_seen)


def ticks_from_change(change: Change[Overs], step_seconds: float = 1.0) -> list[BallTick]:
    """The legal balls one accepted overs change stands for: usually one.

    For an "inferred_ball" change (x.5 -> (x+1).1, the end of the over never
    read), two: first the inferred ball (x+1).0, then the ball that was read.
    The inferred ball's result was shown right after x.5 was last on screen,
    so its tick is placed one sample after that moment; a score change at
    the end of the over then matches it. The ball that was read has no
    "old value last seen" of its own (the old value, x+1.0, never showed).
    """
    if "inferred_ball" not in change.flags or change.before_last_seen is None:
        return [tick_from_change(change)]
    flags = tuple(f for f in change.flags if f != "inferred_ball")
    end_of_over = Overs(change.after.over, 0)
    inferred_ts = min(change.before_last_seen + step_seconds, change.ts)
    return [
        BallTick(ts=inferred_ts, innings=change.innings, over=end_of_over,
                 flags=flags + ("inferred_ball",), before_last_seen=change.before_last_seen),
        BallTick(ts=change.ts, innings=change.innings, over=change.after, flags=flags,
                 before_last_seen=None),
    ]


def align(events: list[ScoreEvent], ticks: list[BallTick] | None,
          tolerance_seconds: float, initial_over: Overs | None = None,
          initial_innings: int = 1, start_ts: float = 0.0) -> list[BallRow]:
    """Build one row per delivery, sorted by time and numbered from 1.

    ticks=None means the broadcaster has no overs box: every score event
    becomes its own row and dot balls cannot be listed.
    `initial_over` is the overs value at the start of the video (in innings
    `initial_innings`), used to name an extra bowled before the first tick.
    `start_ts` is where reading began; the first ball's window starts there.
    """
    events = sorted(events, key=lambda e: e.ts)

    if ticks is None:
        rows = [_row_from_events([e], over="", ts=e.ts, is_extra=False, tick=None)
                for e in events]
        return _number(_add_timing(rows, start_ts))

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
                                         is_extra=False, tick=tick))
        else:
            rows.append(_dot_ball_row(tick))
    for event in extras:
        over = _over_before(event, ticks, initial_over, initial_innings) + "+"
        rows.append(_row_from_events([event], over=over, ts=event.ts, is_extra=True, tick=None))

    rows.sort(key=lambda r: r.timestamp_sec)
    return _number(_add_timing(rows, start_ts))


def _add_timing(rows: list[BallRow], start_ts: float) -> list[BallRow]:
    """Fill in window_start_sec and estimated_ball_sec (rows sorted by time).

    The ball happened after the previous ball's result was shown and before
    its own result was shown. Within that window, the best guess is the last
    moment the old score/overs were still on screen: the scoreboard updates
    a few seconds after the ball, and after a big shot the broadcast cuts to
    a replay that hides the scoreboard.
    """
    window_start = start_ts
    for row in rows:
        row.window_start_sec = min(window_start, row.timestamp_sec)
        guess = row._old_last_seen if row._old_last_seen is not None else row.timestamp_sec
        row.estimated_ball_sec = min(max(guess, row.window_start_sec), row.timestamp_sec)
        window_start = row.timestamp_sec
    return rows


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
        flags=list(tick.flags), _old_last_seen=tick.before_last_seen,
    )


def _row_from_events(events: list[ScoreEvent], over: str, ts: float, is_extra: bool,
                     tick: BallTick | None) -> BallRow:
    flags = list(tick.flags) if tick else []
    for event in events:
        flags.extend(event.flags)
    # The latest sighting of the old state, from the score or the overs:
    # whichever was seen last gives the tighter guess.
    sightings = [e.before_last_seen for e in events]
    if tick is not None:
        sightings.append(tick.before_last_seen)
    sightings = [s for s in sightings if s is not None]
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
        _old_last_seen=max(sightings) if sightings else None,
    )


def _number(rows: list[BallRow]) -> list[BallRow]:
    for i, row in enumerate(rows, start=1):
        row.ball_id = i
    return rows
