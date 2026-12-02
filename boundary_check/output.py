"""Write run outputs (spec section 6.8).

Plain `csv` and `json` from the standard library are enough here, so pandas
is not needed.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .align import BallRow
from .classify import FOUR, SIX
from .pipeline import Reading, RunResult
from .situation import MatchSituation, summary_lines
from .timeutil import format_timestamp

SITUATION_FILE = "situation.json"
PLAYERS_FILE = "players.json"

# Field order of balls.json / balls.csv, as in the spec. The commentary module reads these.
BALL_FIELDS = [
    "ball_id", "innings", "over", "is_extra_delivery", "timestamp_sec", "timestamp",
    "estimated_ball_sec", "estimated_ball_time", "window_start_sec",
    "score_before", "score_after", "runs_delta", "wickets_delta", "label",
    "confidence", "flags", "notes",
]

EVENT_COLUMNS = [
    "timestamp_sec", "timestamp", "innings", "score_before", "score_after",
    "runs_delta", "wickets_delta", "label", "confidence", "flags",
]

READINGS_COLUMNS = [
    "frame_idx", "timestamp_sec", "timestamp", "layout",
    "score_text", "score_conf", "score", "score_ocr_ran",
    "overs_text", "overs_conf", "overs", "overs_ocr_ran",
]


def ball_to_dict(row: BallRow) -> dict:
    return {
        "ball_id": row.ball_id,
        "innings": row.innings,
        "over": row.over,
        "is_extra_delivery": row.is_extra_delivery,
        # When the scoreboard first showed the result (the ball was before this)
        "timestamp_sec": round(row.timestamp_sec, 2),
        "timestamp": format_timestamp(row.timestamp_sec),
        # Best guess of when the ball happened, and the earliest it can have been
        "estimated_ball_sec": round(row.estimated_ball_sec, 2),
        "estimated_ball_time": format_timestamp(row.estimated_ball_sec),
        "window_start_sec": round(row.window_start_sec, 2),
        "score_before": row.score_before,
        "score_after": row.score_after,
        "runs_delta": row.runs_delta,
        "wickets_delta": row.wickets_delta,
        "label": row.label,
        "confidence": round(row.confidence, 3),
        "flags": list(row.flags),
        "notes": row.notes,
    }


def write_balls(balls: list[BallRow], out_dir: Path) -> None:
    records = [ball_to_dict(b) for b in balls]
    (out_dir / "balls.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    with (out_dir / "balls.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BALL_FIELDS)
        writer.writeheader()
        for record in records:
            # CSV has no lists or nulls: join flags with ';' and write None as empty.
            writer.writerow({**record,
                             "flags": ";".join(record["flags"]),
                             "score_before": record["score_before"] or "",
                             "score_after": record["score_after"] or "",
                             "is_extra_delivery": int(record["is_extra_delivery"])})


def write_events_csv(result: RunResult, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(EVENT_COLUMNS)
        for e in result.events:
            writer.writerow([f"{e.ts:.2f}", format_timestamp(e.ts), e.innings, str(e.before),
                             str(e.after), e.runs_delta, e.wickets_delta, e.label,
                             f"{e.confidence:.3f}", ";".join(e.flags)])


def write_readings_csv(readings: list[Reading], path: Path) -> None:
    """One row per sampled second: raw OCR text, confidence and parsed value.

    This is the main tool for fixing OCR problems: filter on rows where the
    text is not empty but `score` is, to see what the OCR got wrong.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(READINGS_COLUMNS)
        for r in readings:
            writer.writerow([
                r.frame_idx, f"{r.ts:.2f}", format_timestamp(r.ts), r.layout,
                r.score_text, f"{r.score_conf:.3f}", "" if r.score is None else str(r.score),
                int(r.score_ocr_ran),
                "" if r.overs_text is None else r.overs_text, f"{r.overs_conf:.3f}",
                "" if r.overs is None else str(r.overs), int(r.overs_ocr_ran),
            ])


def summary_text(result: RunResult, scoreboard_source: str, every_seconds: float,
                 situation: MatchSituation | None = None,
                 players: list[dict] | None = None) -> str:
    readings = result.readings
    n = len(readings)
    video_seconds = n * every_seconds
    lines = [
        f"Video: {result.video.path}",
        f"  {result.video.width}x{result.video.height}, {result.video.fps:.2f} fps, "
        f"{format_timestamp(result.video.duration_sec)} long",
        f"Scoreboard: {scoreboard_source}",
        f"Run time: {result.elapsed_sec:.1f} s"
        + (f" ({result.elapsed_sec / 60 / (video_seconds / 3600):.1f} min per hour of video)"
           if video_seconds else ""),
        f"Sampled seconds: {n}",
        f"Score parse rate: {_rate(sum(r.score is not None for r in readings), n)}",
    ]
    if result.ticks is not None:
        lines.append(f"Overs parse rate: {_rate(sum(r.overs is not None for r in readings), n)}")
    lines.append(f"OCR runs: {result.ocr_runs} for {result.boxes} box(es) over {n} seconds "
                 f"({result.ocr_refreshes} forced by the safety refresh; the rest of the time "
                 "the box had not changed and the last text was reused)")
    used = Counter(r.layout for r in readings if r.score is not None)
    if len(used) > 1:
        lines.append("Readings per layout: " + ", ".join(f"layout {k}: {v}" for k, v in sorted(used.items())))
    lines.append("")

    for innings in sorted({b.innings for b in result.balls}):
        rows = [b for b in result.balls if b.innings == innings]
        labels = Counter(b.label for b in rows)
        legal = sum(not b.is_extra_delivery for b in rows)
        lines.append(f"Innings {innings}: SIX {labels[SIX]}, FOUR {labels[FOUR]}, "
                     f"rows {len(rows)} ({legal} legal balls, {len(rows) - legal} extras)")
    labels = Counter(b.label for b in result.balls)
    lines.append(f"Total: SIX {labels[SIX]}, FOUR {labels[FOUR]}, rows {len(result.balls)}, "
                 f"score changes {len(result.events)}")
    if result.ticks is None:
        lines.append("No overs on the scoreboard: dot balls are not listed, only score changes.")

    flags = Counter(flag for b in result.balls for flag in b.flags)
    lines.append("Flags: " + (", ".join(f"{k} {v}" for k, v in sorted(flags.items())) or "none"))
    for kind, c in result.corrections:
        lines.append(f"Corrected a misread {kind}: {c.before} was replaced by {c.after} at "
                     f"{format_timestamp(c.ts)} (no event; any boundary in between is missed)")
    if situation is not None:
        lines += ["", *summary_lines(situation)]
    if players is not None:
        named = [p["striker"] for p in players if p["striker"]]
        lines += ["", f"Batter named for {len(named)} of {len(players)} balls"
                  + (f": {', '.join(sorted(set(named)))}" if named
                     else " (no batter names found on the scoreboard)")]
    return "\n".join(lines) + "\n"


def write_run_outputs(result: RunResult, out_dir: Path, scoreboard_source: str,
                      every_seconds: float, debug: bool,
                      situation: MatchSituation | None = None,
                      players: list[dict] | None = None) -> str:
    """Write every output file. Returns the summary text."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_balls(result.balls, out_dir)
    write_events_csv(result, out_dir / "events.csv")
    if situation is not None:
        (out_dir / SITUATION_FILE).write_text(json.dumps(situation.to_dict(), indent=2),
                                              encoding="utf-8")
    if players is not None:
        (out_dir / PLAYERS_FILE).write_text(json.dumps(players, indent=2), encoding="utf-8")
    if debug:
        write_readings_csv(result.readings, out_dir / "readings.csv")
    summary = summary_text(result, scoreboard_source, every_seconds, situation, players)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    return summary


def _rate(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.1f}%)" if whole else "0/0"
