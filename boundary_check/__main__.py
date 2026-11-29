"""Command-line entry point: python -m boundary_check {run,evaluate} ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .timeutil import parse_timestamp

# Relative to the project folder, so the command works from any current directory
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "broadcasters.yaml"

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
    try:
        config = load_config(args.config)
        broadcaster = config.broadcaster(args.broadcaster) if args.broadcaster else None
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    if not args.video.is_file():
        print(f"Video not found: {args.video}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.start is not None and args.end is not None and args.end <= args.start:
        print("--end must be later than --start", file=sys.stderr)
        return EXIT_BAD_INPUT
    if broadcaster is not None and broadcaster.score_box is None:
        print(f"Broadcaster '{broadcaster.name}' has no score_box yet. "
              f"Run tools/calibrate_roi.py first.", file=sys.stderr)
        return EXIT_BAD_INPUT

    # Imported here so --help and input errors stay fast (OpenCV and OCR are heavy).
    from .ocr import OcrError, make_engine
    from .output import write_run_outputs
    from .pipeline import detect
    from .video import VideoError

    try:
        engine = make_engine(config.settings)
    except OcrError as exc:
        print(f"OCR error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    try:
        if broadcaster is not None:
            scoreboard = broadcaster
            source = f"boxes calibrated by hand for broadcaster '{broadcaster.name}'"
        else:
            found = _find_or_reuse(args, engine, config.settings)
            if found is None:
                return EXIT_BAD_INPUT
            scoreboard, source = found

        print(f"Reading the scoreboard in {args.video} every second ...")
        result = detect(args.video, scoreboard, config.settings, engine, args.start, args.end,
                        crops_dir=args.out / "crops" if args.debug else None,
                        first_innings=args.first_innings, show_progress=True)
    except (VideoError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    summary = write_run_outputs(result, args.out, source,
                                config.settings.sample_every_seconds, args.debug)
    print(summary)
    written = "balls.json, balls.csv, events.csv, summary.txt"
    if args.debug:
        written += ", readings.csv and crops/"
    print(f"Wrote {written} to {args.out}")
    return EXIT_OK


def _find_or_reuse(args: argparse.Namespace, engine, settings):
    """Pass 1: find the scoreboard (or reuse what an earlier run found).

    Returns (layouts, description), or None after printing why it failed.
    """
    from .find import (CHECK_IMAGE, SCOREBOARD_FILE, describe, find_scoreboard, load_found,
                       save_found, write_check_image)
    from .pipeline import layouts_from_found

    if not hasattr(engine, "detect"):
        print("Finding the scoreboard automatically needs EasyOCR (ocr_engine: easyocr). "
              "Use it, or calibrate by hand and pass --broadcaster.", file=sys.stderr)
        return None

    layouts = None if args.find_again else load_found(args.video, args.out)
    if layouts:
        print(f"Using the scoreboard found by an earlier run ({args.out / SCOREBOARD_FILE}). "
              "Add --find-again to search again.")
    else:
        found = find_scoreboard(args.video, engine, settings, args.start, args.end)
        if not found.located.found:
            print(f"Could not find the scoreboard automatically. {found.located.message}\n"
                  "Calibrate it by hand with tools/calibrate_roi.py and pass --broadcaster.",
                  file=sys.stderr)
            return None
        layouts = found.located.layouts
        save_found(found, args.video, args.out)

    print("Scoreboard found:")
    print(describe(layouts))
    check = write_check_image(args.video, layouts, args.out)
    print(f"Check that the boxes sit on the score: {check}")
    source = (f"found automatically, {len(layouts)} layout(s) "
              f"(see {CHECK_IMAGE} and {SCOREBOARD_FILE})")
    return layouts_from_found(layouts), source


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
