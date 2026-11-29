"""Draw the score and overs boxes for one broadcaster and save them to the config.

    python tools/calibrate_roi.py --video data/videos/match1.mp4 --at 00:20:00 \
        --broadcaster psl_2025

A window shows the frame at --at. Drag a tight box around the score digits
(e.g. "145-3") and press ENTER. Then do the same for the overs (e.g. "16.4"),
or press C to skip if the overlay has no overs counter.

Without a display, or with --manual, the frame is saved as a PNG and you type
the boxes as "x y w h" (read the pixel position in any image viewer; Paint
shows it in the bottom bar).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

# Running `python tools/calibrate_roi.py` puts tools/ on the import path, not
# the project root, so the package would not be found without this.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from boundary_check.config import Box, ConfigError, load_config, save_broadcaster_boxes  # noqa: E402
from boundary_check.roi import clamp_box, crop  # noqa: E402
from boundary_check.timeutil import parse_timestamp  # noqa: E402
from boundary_check.video import VideoError, read_frame_at  # noqa: E402

DEFAULT_CONFIG = ROOT / "config" / "broadcasters.yaml"
# Small videos (e.g. 640x360) are shown enlarged so a tight box is easy to draw.
MAX_DISPLAY_WIDTH = 1600


def display_zoom(frame_width: int) -> int:
    return max(1, MAX_DISPLAY_WIDTH // frame_width)


def unzoom_box(box: Box, zoom: int) -> Box:
    """Map a box drawn on the enlarged display back to the original frame.

    Rounds outwards so the box never loses a pixel row of the digits.
    """
    x, y, w, h = box
    x0, y0 = math.floor(x / zoom), math.floor(y / zoom)
    x1, y1 = math.ceil((x + w) / zoom), math.ceil((y + h) / zoom)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def parse_box_text(text: str) -> Box | None:
    """Accept '100 50 80 30', '100,50,80,30' or '[100, 50, 80, 30]'."""
    numbers = re.findall(r"-?\d+", text)
    if len(numbers) != 4:
        return None
    x, y, w, h = (int(n) for n in numbers)
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def gui_available() -> bool:
    try:
        cv2.namedWindow("calibrate_check")
        cv2.destroyWindow("calibrate_check")
        return True
    except cv2.error:
        return False


def select_box_gui(frame, title: str, zoom: int) -> Box | None:
    shown = frame
    if zoom > 1:
        # Nearest-neighbour keeps pixel edges sharp, so the box edges are easy to place.
        shown = cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    box = cv2.selectROI(title, shown, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    if box[2] == 0 or box[3] == 0:  # cancelled with C
        return None
    return unzoom_box(tuple(int(v) for v in box), zoom)


def ask_box(prompt: str, width: int, height: int, optional: bool) -> Box | None:
    while True:
        try:
            text = input(prompt).strip()
        except EOFError:
            raise SystemExit("No input received; calibration cancelled, nothing saved.") from None
        if not text and optional:
            return None
        box = parse_box_text(text)
        if box is None:
            print("  Please enter four whole numbers: x y w h (w and h above 0).")
            continue
        if clamp_box(box, width, height) != box:
            print(f"  That box goes outside the {width}x{height} frame. Try again.")
            continue
        return box


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Draw the scoreboard boxes for a broadcaster.")
    parser.add_argument("--video", required=True, type=Path, help="a match video from this broadcaster")
    parser.add_argument("--at", required=True, type=parse_timestamp,
                        help="time of a frame where the scoreboard is visible, e.g. 00:20:00")
    parser.add_argument("--broadcaster", required=True,
                        help="name to save the boxes under, e.g. psl_2025")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="config file to update (default: config/broadcasters.yaml)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="where to save the check images "
                             "(default: outputs/calibration/<broadcaster>)")
    parser.add_argument("--manual", action="store_true",
                        help="type the boxes instead of drawing them in a window")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.broadcaster):
        print("Broadcaster name may only use letters, digits and _ (e.g. psl_2025).", file=sys.stderr)
        return 1

    try:
        load_config(args.config)  # fail now, before any drawing, if the file is broken
        frame = read_frame_at(args.video, args.at)
    except (ConfigError, VideoError) as exc:
        print(exc, file=sys.stderr)
        return 1

    height, width = frame.shape[:2]
    out_dir = args.out_dir or ROOT / "outputs" / "calibration" / args.broadcaster
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_png = out_dir / "calib_frame.png"
    cv2.imwrite(str(frame_png), frame)

    if not args.manual and gui_available():
        zoom = display_zoom(width)
        score_box = select_box_gui(frame, "SCORE: drag around the digits only, ENTER = ok, C = cancel", zoom)
        overs_box = None
        if score_box is not None:
            overs_box = select_box_gui(frame, "OVERS: drag around e.g. 16.4, ENTER = ok, C = skip", zoom)
    else:
        print(f"Frame saved to {frame_png} ({width}x{height}).")
        print("Open it in an image viewer and read the pixel positions of the boxes.")
        score_box = ask_box("Score box as x y w h: ", width, height, optional=False)
        overs_box = ask_box("Overs box as x y w h (leave empty if there is none): ",
                            width, height, optional=True)

    if score_box is None:
        print("No score box drawn; nothing saved.", file=sys.stderr)
        return 1

    cv2.imwrite(str(out_dir / "calib_score.png"), crop(frame, score_box))
    marked = frame.copy()
    cv2.rectangle(marked, score_box[:2], (score_box[0] + score_box[2], score_box[1] + score_box[3]),
                  (0, 255, 0), 1)
    if overs_box is not None:
        cv2.imwrite(str(out_dir / "calib_overs.png"), crop(frame, overs_box))
        cv2.rectangle(marked, overs_box[:2], (overs_box[0] + overs_box[2], overs_box[1] + overs_box[3]),
                      (255, 0, 0), 1)
    cv2.imwrite(str(out_dir / "calib_boxes.png"), marked)

    try:
        save_broadcaster_boxes(args.config, args.broadcaster, (width, height), score_box, overs_box)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1

    print(f"Saved '{args.broadcaster}' to {args.config}")
    print(f"  reference_resolution: [{width}, {height}]")
    print(f"  score_box: {list(score_box)}")
    print(f"  overs_box: {list(overs_box) if overs_box else None}")
    print(f"Check the crops in {out_dir}: calib_score.png and calib_overs.png should show")
    print("only the digits, with no team name, logo or batter panel.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
