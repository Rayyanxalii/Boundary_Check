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

    An "inferred_ball" change skipped some balls that were bowled but never
    read (1.3 -> 1.5: ball 1.4; x.5 -> (x+1).1: the end of the over). Those
    balls come first, flagged "inferred_ball", then the ball that was read.

    Timing: the first missed ball's result was shown right after the old
    value was last on screen, so its tick is placed one sample after that
    moment; a score change on that ball then matches it. Any further missed
    balls are spread evenly up to the ball that was read: their real times
    are unknown. The ball that was read has no "old value last seen" of its
    own (the value before it never showed).
    """
    if "inferred_ball" not in change.flags or change.before_last_seen is None:
        return [tick_from_change(change)]
    flags = tuple(f for f in change.flags if f != "inferred_ball")
    missed = [Overs(b // 6, b % 6) for b in range(change.before.balls + 1, change.after.balls)]
    if not missed:
        return [tick_from_change(change)]
    first = min(change.before_last_seen + step_seconds, change.ts)
    spacing = (change.ts - first) / len(missed)
    ticks = [BallTick(ts=first + i * spacing, innings=change.innings, over=over,
                      flags=flags + ("inferred_ball",),
                      before_last_seen=change.before_last_seen if i == 0 else None)
             for i, over in enumerate(missed)]
    ticks.append(BallTick(ts=change.ts, innings=change.innings, over=change.after, flags=flags,
                          before_last_seen=None))
    return ticks


# Score changes this close together are one ball whose runs the scoreboard
# added in steps, as the batters ran them (WI vs IND: 8-1, 9-1, 10-1, 11-1 at
# 4-second intervals for a 3). Two deliveries are always much further apart.
SCORE_STEP_SECONDS = 6.0


def align(events: list[ScoreEvent], ticks: list[BallTick] | None,
          tolerance_seconds: float, initial_over: Overs | None = None,
          initial_innings: int = 1, start_ts: float = 0.0,
          initial_over_ts: float | None = None, initial_score: str | None = None,
          score_resets: list[tuple[float, str]] = ()) -> list[BallRow]:
    """Build one row per delivery, sorted by time and numbered from 1.

    ticks=None means the broadcaster has no overs box: every score event
    becomes its own row and dot balls cannot be listed.
    `initial_over` is the overs value at the start of the video (in innings
    `initial_innings`), first seen at `initial_over_ts`; it names an extra
    bowled before the first tick, and can itself be a ball (_with_start_tick).
    `initial_score` is the score at the start, for dot balls before any change;
    `score_resets` are silent score corrections, (time, corrected score).
    `start_ts` is where reading began; the first ball's window starts there.
    """
    groups = _group_steps(sorted(events, key=lambda e: e.ts))

    if ticks is None:
        rows = [_row_from_events(g, over="", ts=g[0].ts, is_extra=False, tick=None)
                for g in groups]
        return _number(_fill_scores(_add_timing(rows, start_ts), initial_score, score_resets))

    ticks = sorted(ticks, key=lambda t: t.ts)
    ticks = _with_start_tick(ticks, groups, initial_over, initial_over_ts, initial_innings,
                             tolerance_seconds)
    attached: list[list[ScoreEvent]] = [[] for _ in ticks]
    extras: list[list[ScoreEvent]] = []

    for group in groups:
        # Prefer a ball that has no score change yet. Only if every nearby
        # ball is taken, merge into one: two quick updates within seconds are
        # one delivery shown in two steps, not two deliveries.
        index = _nearest_tick(group[0], ticks, attached, tolerance_seconds, want_free=True)
        if index is None:
            index = _nearest_tick(group[0], ticks, attached, tolerance_seconds, want_free=False)
        if index is None:
            extras.append(group)
        else:
            attached[index].extend(group)

    rows = []
    for tick, tick_events in zip(ticks, attached):
        if tick_events:
            rows.append(_row_from_events(tick_events, over=str(tick.over), ts=tick.ts,
                                         is_extra=False, tick=tick))
        else:
            rows.append(_dot_ball_row(tick))
    for group in extras:
        over = _over_before(group[0], ticks, initial_over, initial_innings) + "+"
        rows.append(_row_from_events(group, over=over, ts=group[0].ts, is_extra=True, tick=None))

    rows.sort(key=lambda r: r.timestamp_sec)
    return _number(_fill_scores(_add_timing(rows, start_ts), initial_score, score_resets))


def _group_steps(events: list[ScoreEvent]) -> list[list[ScoreEvent]]:
    """Group score changes that are one ball shown in steps (time-sorted input)."""
    groups: list[list[ScoreEvent]] = []
    for event in events:
        last = groups[-1][-1] if groups else None
        if (last is not None and event.innings == last.innings
                and event.ts - last.ts <= SCORE_STEP_SECONDS):
            groups[-1].append(event)
        else:
            groups.append([event])
    return groups


def _with_start_tick(ticks: list[BallTick], groups: list[list[ScoreEvent]],
                     initial_over: Overs | None, initial_over_ts: float | None,
                     initial_innings: int, tolerance: float) -> list[BallTick]:
    """The first overs value read is normally only the starting point (the
    ball behind it was bowled before the video began). But if the score
    changed at the same moment, that ball was bowled right at the start: in
    WI vs IND, 0.1 and the wicket 0-0 -> 0-1 both appeared at 5 s. Then the
    first overs value is a ball too."""
    if initial_over is None or initial_over_ts is None:
        return ticks
    first_tick_ts = ticks[0].ts if ticks else float("inf")
    for group in groups:
        event = group[0]
        if (event.innings == initial_innings and event.ts < first_tick_ts
                and abs(event.ts - initial_over_ts) <= tolerance):
            return [BallTick(ts=initial_over_ts, innings=initial_innings, over=initial_over)] + ticks
    return ticks


def _fill_scores(rows: list[BallRow], initial_score: str | None,
                 score_resets: list[tuple[float, str]] = ()) -> list[BallRow]:
    """Dot balls: the score did not change, so before = after = the score then.

    Within each innings, the score before the first change is that change's
    "before" (or `initial_score` if the innings has no change at all).
    `score_resets` are (time, score) of silent score corrections: from then
    on the corrected score is the current one (PAK vs ENG: the broadcaster's
    temporary 2-1 was replaced by 3-0, and dot balls after that show 3-0).
    """
    resets = sorted(score_resets)
    for innings in dict.fromkeys(r.innings for r in rows):
        segment = [r for r in rows if r.innings == innings]
        current = next((r.score_before for r in segment if r.score_before), None)
        if current is None and innings == segment[0].innings == rows[0].innings:
            current = initial_score
        last_ts = None
        for row in segment:
            for ts, score in resets:
                if (last_ts is None or ts > last_ts) and ts <= row.timestamp_sec:
                    current = score
            last_ts = row.timestamp_sec
            if row.score_before is None:
                row.score_before = row.score_after = current
            else:
                current = row.score_after
    return rows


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
        distance = _distance_to_ball(event.ts, tick)
        if distance <= tolerance and (best_distance is None or distance < best_distance):
            best_index, best_distance = i, distance
    return best_index


def _distance_to_ball(ts: float, tick: BallTick) -> float:
    """How far a score change is from a ball, in seconds.

    The overs changed somewhere between the old value's last sighting and
    the new value's first reading. If the overs were unreadable in between,
    that window can be long (PAK vs ENG: 3.5 last seen at 1076 s, "4 /20" first
    read at 1167 s, and the single on ball 4.0 shown at 1093 s). A score
    change inside the window belongs to the ball (distance 0). A real extra
    stays outside it, because the old overs are still seen after it.
    """
    start = tick.before_last_seen if tick.before_last_seen is not None else tick.ts
    if start <= ts <= tick.ts:
        return 0.0
    return min(abs(ts - tick.ts), abs(ts - start))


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
    # No score change on this ball. The score is filled in afterwards by
    # _fill_scores(), from the rows around it.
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
