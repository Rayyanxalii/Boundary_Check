"""Turn pasted ball-by-ball commentary into a ground-truth CSV (spec section 7.1).

    python tools/commentary_to_truth.py --commentary data/truth/match1_inn1.txt \
        data/truth/match1_inn2.txt --out data/truth/match1.csv

Copy the commentary of one innings from ESPNcricinfo or Cricbuzz into a text
file by hand (do not scrape the sites), one file per innings, in innings order.

How the text is read:
- A ball starts at a line beginning with an over number such as "16.4".
- Its result line is the first line reading "Bowler to Batter," ("Afridi to Babar, SIX, ...").
- The label comes from the upper-case words SIX or FOUR on that line, which is
  how both sites mark boundaries. Anything else is NO BOUNDARY.
- "wide" or "no ball" on that line marks an extra delivery.
- Pasted newest-first (as ESPNcricinfo shows it) is detected and reversed.

Always spot-check about 10 rows against the video afterwards.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `boundary_check` imports when run as a script

from boundary_check.classify import FOUR, NO_BOUNDARY, SIX  # noqa: E402

# Over number at the start of a line; ball 1..6 (extras repeat a number, never exceed 6)
BALL_START = re.compile(r"^\s*(\d{1,2})\.([1-6])(?!\d)\s*(.*)$")
# "Bowler to Batter," - the comma after the batter's name separates a real
# result line from prose that merely contains " to " ("2.5 overs to go.").
RESULT_LINE = re.compile(r"\w to [^,]+,")
EXTRA = re.compile(r"\bwides?\b|\bno[- ]?balls?\b", re.IGNORECASE)
TRUTH_COLUMNS = ["innings", "over", "is_extra", "label", "text"]


@dataclass(frozen=True)
class TruthBall:
    innings: int
    over: str
    is_extra: bool
    label: str
    text: str     # the result line, kept for spot-checking

    @property
    def balls(self) -> int:
        over, ball = self.over.split(".")
        return int(over) * 6 + int(ball)


def parse_commentary(text: str, innings: int) -> tuple[list[TruthBall], int]:
    """Return (balls in time order, number of skipped entries)."""
    entries: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        start = BALL_START.match(line)
        if start:
            entries.append((f"{start.group(1)}.{start.group(2)}", [start.group(3)]))
        elif entries:
            entries[-1][1].append(line)

    balls, skipped = [], 0
    for over, lines in entries:
        result_line = next((ln.strip() for ln in lines if RESULT_LINE.search(ln)), None)
        # Every real ball names bowler and batter ("X to Y,"). An entry without
        # that is a number in the prose (e.g. "2.5 overs to go"), not a ball.
        if result_line is None:
            skipped += 1
            continue
        label = SIX if re.search(r"\bSIX\b", result_line) else \
            FOUR if re.search(r"\bFOUR\b", result_line) else NO_BOUNDARY
        balls.append(TruthBall(innings, over, bool(EXTRA.search(result_line)), label,
                               result_line[:100]))

    # Newest-first text has more steps down than up.
    downs = sum(b.balls < a.balls for a, b in zip(balls, balls[1:]))
    ups = sum(b.balls > a.balls for a, b in zip(balls, balls[1:]))
    if downs > ups:
        balls.reverse()
    return balls, skipped


def write_truth_csv(balls: list[TruthBall], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(TRUTH_COLUMNS)
        for b in balls:
            writer.writerow([b.innings, b.over, int(b.is_extra), b.label, b.text])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turn pasted commentary into a truth CSV.")
    parser.add_argument("--commentary", required=True, nargs="+", type=Path,
                        help="one text file per innings, in innings order")
    parser.add_argument("--first-innings", type=int, default=1,
                        help="innings number of the first file (default 1)")
    parser.add_argument("--out", required=True, type=Path, help="truth CSV to write")
    args = parser.parse_args(argv)

    all_balls = []
    for offset, path in enumerate(args.commentary):
        if not path.is_file():
            print(f"Commentary file not found: {path}", file=sys.stderr)
            return 1
        innings = args.first_innings + offset
        balls, skipped = parse_commentary(path.read_text(encoding="utf-8"), innings)
        if not balls:
            print(f"No balls found in {path}. Each ball should start with a line like "
                  f"'16.4 Afridi to Babar, SIX, ...'", file=sys.stderr)
            return 1
        legal = sum(not b.is_extra for b in balls)
        print(f"Innings {innings} ({path.name}): {len(balls)} deliveries "
              f"({legal} legal, {len(balls) - legal} extras), "
              f"SIX {sum(b.label == SIX for b in balls)}, FOUR {sum(b.label == FOUR for b in balls)}"
              + (f"; skipped {skipped} line(s) that looked like an over number but "
                 f"named no bowler/batter" if skipped else ""))
        all_balls += balls

    write_truth_csv(all_balls, args.out)
    print(f"Wrote {args.out}")
    print("Check: the FOUR and SIX counts should match the scorecard's 4s and 6s columns. "
          "Spot-check about 10 rows against the video.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
