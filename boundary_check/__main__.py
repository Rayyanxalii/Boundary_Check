"""Command-line entry point: python -m boundary_check {run,evaluate} ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH as DEFAULT_CONFIG
from .timeutil import parse_timestamp

EXIT_OK = 0
EXIT_BAD_INPUT = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m boundary_check",
        description="Label every delivery in a cricket match video as SIX, FOUR or NO BOUNDARY "
                    "by reading the scoreboard overlay with OCR.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="{run,evaluate}")

    run = sub.add_parser("run", help="detect boundaries in a match video")
    run.add_argument("--video", required=True, type=Path, help="path to the match video (.mp4)")
    run.add_argument("--out", required=True, type=Path, help="output folder for this run")
    run.add_argument("--broadcaster", default=None,
                     help="use boxes calibrated by hand for this broadcaster (from the config); "
                          "leave out to find the scoreboard automatically")
    run.add_argument("--find-again", action="store_true",
                     help="search for the scoreboard again, even if an earlier run found it")
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                     help="broadcaster config file (default: config/broadcasters.yaml)")
    run.add_argument("--start", type=parse_timestamp, default=None,
                     help="start time in the video, e.g. 00:05:00")
    run.add_argument("--end", type=parse_timestamp, default=None,
                     help="end time in the video, e.g. 03:10:00")
    run.add_argument("--first-innings", type=int, default=1, choices=(1, 2, 3, 4),
                     help="innings the video starts in (default 1; use 2 for a video of the chase)")
    run.add_argument("--debug", action="store_true",
                     help="also save every OCR'd crop and a readings.csv for troubleshooting")

    ev = sub.add_parser("evaluate", help="compare predictions with ground truth")
    ev.add_argument("--pred", required=True, type=Path, help="predicted balls.csv")
    ev.add_argument("--truth", required=True, type=Path, help="ground truth CSV")
    ev.add_argument("--out", required=True, type=Path, help="where to write the report (.txt)")

    return parser


def cmd_run(args: argparse.Namespace) -> int:
    # The same function the Python API uses, so both behave the same way.
    from .api import BoundaryCheckError, run_boundary_check

    try:
        out = run_boundary_check(
            args.video, first_innings=args.first_innings, out_dir=args.out,
            start=args.start, end=args.end, broadcaster=args.broadcaster, config=args.config,
            find_again=args.find_again, debug=args.debug, progress=print)
    except BoundaryCheckError as exc:
        print(exc, file=sys.stderr)
        return EXIT_BAD_INPUT

    print(out.summary)
    written = "balls.json, balls.csv, events.csv, summary.txt"
    if out.situation is not None:
        written += ", situation.json"
    if out.players is not None:
        written += ", players.json"
    if args.debug:
        written += ", readings.csv and crops/"
    print(f"Wrote {written} to {args.out}")
    return EXIT_OK


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import EvaluationError, evaluate_files, format_report

    try:
        result = evaluate_files(args.pred, args.truth)
    except EvaluationError as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    # The run's summary.txt (next to balls.csv) holds the parse rate and run time.
    summary_path = args.pred.parent / "summary.txt"
    run_summary = summary_path.read_text(encoding="utf-8") if summary_path.is_file() else None

    report = format_report(result, args.pred, args.truth, run_summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {args.out}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    return cmd_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
