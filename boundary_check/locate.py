"""Find the scoreboard automatically: the "find" half of find-then-follow.

Input: the text that OCR found in a few dozen sampled frames, with positions
(`FrameText`). Output: where the score and overs sit (`Layout`), as boxes the
fast per-second reader can crop. No calibration per broadcaster is needed.

How the real scoreboard is told apart from other text:
1. Its text looks like a score: "137-6", "3/145", often with the overs after it
   ("137-6 19.2"). Bowler figures ("2.4-0-31-1"), run rates ("7.21") and
   plain numbers ("312") do not match the pattern.
2. It sits in the same place in many frames: candidates are grouped by position.
3. Its numbers only go up over time (apart from a new innings). A static
   graphic that happens to look like a score (e.g. the first-innings total
   "ENG 160-7") never changes, so a changing candidate wins over it.

This module runs no OCR, so it is tested with made-up detections.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import median

from .config import Box
from .parse import MAX_RUNS, MAX_WICKETS
from .stabilizer import INNINGS_RESET_MAX_RUNS

MIN_PIECE_CONF = 0.3          # OCR pieces less certain than this are ignored
MIN_FRAMES_MAIN = 3           # the main scoreboard must be found in at least this many frames
MIN_FRAMES_EXTRA = 2          # ...and a second layout in at least this many
MIN_CONSISTENCY = 0.8         # share of time steps where the score did not go backwards
MAX_LAYOUTS = 3
OVERS_MAX_GAP_HEIGHTS = 4     # a separate overs piece must be this close (in text heights)
MAIN_FRAMES_SHARE = 0.5       # candidates seen at least this share as often as the most-seen...
                              # ...compete on text size: the team score is the biggest number
PAD_HEIGHT_FRACTION = 0.25    # margin added around a box, as a share of the text height
OUTLIER_HEIGHTS = 2.0         # a box edge this far (in text heights) from the usual is a glitch
SAME_SPOT_HEIGHTS = 1.0       # how far (in text heights) a box's anchor may move between frames
MIN_AGREEMENT = 0.8           # a second layout must match the main score this often...
AGREE_RUNS = 12               # ...where "match" means runs within this (balls in between)


@dataclass(frozen=True)
class TextPiece:
    box: Box          # x, y, w, h in full-frame pixels
    text: str
    conf: float


@dataclass(frozen=True)
class FrameText:
    ts: float
    pieces: tuple[TextPiece, ...]


@dataclass(frozen=True)
class ScoreCandidate:
    """Score-like text found in one frame."""
    ts: float
    piece: TextPiece
    first: int                    # the two numbers as written: "137-6" -> 137, 6
    second: int
    overs_in_piece: str | None    # overs written right after the score, e.g. "19.2"
    overs_piece: TextPiece | None  # or a separate overs piece on the same line


@dataclass(frozen=True)
class Layout:
    """One place where the scoreboard shows the score."""
    score_box: Box
    overs_box: Box | None         # a separate overs box, if the overs are shown apart
    overs_in_score_box: bool      # True when the overs follow the score in score_box
    score_format: str             # runs_first ("145-3") or wickets_first ("3/145")
    frames_seen: int
    consistency: float
    examples: tuple[str, ...]     # a few texts read there, for the check image
    example_ts: float = 0.0       # a moment when it was seen, for the check image


@dataclass
class LocateResult:
    layouts: list[Layout] = field(default_factory=list)   # main layout first
    frames_searched: int = 0
    frames_with_score: int = 0
    message: str = ""

    @property
    def found(self) -> bool:
        return bool(self.layouts)


# ------------------------------------------------------------- text patterns

# Two numbers joined by - or /, not part of a longer chain like "2.4-0-31-1".
_SCORE = re.compile(r"(?<![\d./-])(\d{1,3})\s*([-/])\s*(\d{1,3})(?![\d./-])")
# Overs written straight after the score: "19", "19.2", "(19.2)", "19.2 ov".
_OVERS_AFTER = re.compile(r"^\s*[(\[]?\s*(\d{1,2}(?:\.[0-5])?)(?![\d.])")
# A separate overs piece, as OCR actually returns it: "16.4", "(16.4 ov)",
# "OVERS 16.4", "2.4 /20" (out of 20 overs), but also with the small decimal
# point lost ("24" for 2.4, "0." for 0.1). Only the box's POSITION is taken
# from these pieces; the values are read later, every second, by parse_overs().
# To keep other numbers out, the piece must be right next to the score
# (OVERS_MAX_GAP_HEIGHTS) and nothing else may be in it.
_OVERS_PIECE = re.compile(r"^\s*(?:ov(?:ers)?\.?\s*)?[(\[]?\s*\d{1,2}(?:\.\d?)?\s*(?:/\s*\d{1,3})?"
                          r"\s*[)\]]?\s*(?:ov(?:ers)?)?\s*$", re.IGNORECASE)


def score_candidates(frame: FrameText) -> list[ScoreCandidate]:
    """All score-like texts in one frame, with any overs next to them."""
    found = []
    for piece in frame.pieces:
        if piece.conf < MIN_PIECE_CONF:
            continue
        match = _SCORE.search(piece.text)
        if not match:
            continue
        first, second = int(match.group(1)), int(match.group(3))
        if not (_valid(first, second) or _valid(second, first)):
            continue
        after = _OVERS_AFTER.match(piece.text[match.end():])
        overs_in_piece = after.group(1) if after else None
        overs_piece = None if overs_in_piece else _nearby_overs_piece(piece, frame)
        found.append(ScoreCandidate(frame.ts, piece, first, second, overs_in_piece, overs_piece))
    return found


def _valid(runs: int, wickets: int) -> bool:
    return 0 <= runs <= MAX_RUNS and 0 <= wickets <= MAX_WICKETS


def _nearby_overs_piece(score: TextPiece, frame: FrameText) -> TextPiece | None:
    """The overs piece closest to the score: beside it on the same line
    ("145-3 | 16.4"), or stacked right above or below it (small "4.1"
    printed over a big "40-2")."""
    best, best_gap = None, None
    for piece in frame.pieces:
        if piece is score or piece.conf < MIN_PIECE_CONF or not _OVERS_PIECE.match(piece.text):
            continue
        if _same_line(score.box, piece.box):
            gap = _horizontal_gap(score.box, piece.box)
        elif _stacked(score.box, piece.box):
            gap = _vertical_gap(score.box, piece.box)
        else:
            continue
        if gap <= OVERS_MAX_GAP_HEIGHTS * score.box[3] and (best_gap is None or gap < best_gap):
            best, best_gap = piece, gap
    return best


# ------------------------------------------------------------------ locating

def locate(frames: list[FrameText], frame_size: tuple[int, int]) -> LocateResult:
    """Decide where the scoreboard is. `frame_size` is (width, height)."""
    result = LocateResult(frames_searched=len(frames))
    candidates = [c for frame in frames for c in score_candidates(frame)]
    result.frames_with_score = len({c.ts for c in candidates})
    if not candidates:
        result.message = ("No score-like text (such as 145-3 or 3/145) was found in "
                          f"{len(frames)} sampled frames.")
        return result

    clusters = _group_by_position(candidates)
    scored = [_describe(cluster) for cluster in clusters]
    usable = [s for s in scored if s["consistency"] >= MIN_CONSISTENCY]
    main = [s for s in usable if s["frames"] >= MIN_FRAMES_MAIN]
    if not main:
        result.message = (f"Score-like text was found in {result.frames_with_score} of "
                          f"{len(frames)} frames, but never steadily in one place with "
                          "numbers that only go up. Calibrate this video by hand.")
        return result

    best = _choose_main(main)
    main = [best] + [s for s in main if s is not best]
    chosen = [main[0]]
    for other in sorted(usable, key=lambda s: s["frames"], reverse=True):
        if len(chosen) == MAX_LAYOUTS:
            break
        if other is main[0] or other["frames"] < MIN_FRAMES_EXTRA:
            continue
        # A second layout must show the same score as the main one at about
        # the same time. This rejects other score-shaped panels, such as a
        # bowler's figures ("0-29 2.2") or a first-innings total.
        if _agreement(other["values"], main[0]["values"]) >= MIN_AGREEMENT:
            chosen.append(other)

    frames_by_ts = {f.ts: f for f in frames}
    result.layouts = [_to_layout(s, frames_by_ts, frame_size) for s in chosen]
    return result


def _choose_main(main: list[dict]) -> dict:
    """The team score among the steady, score-like candidates.

    1. A changing score beats a static one (e.g. a first-innings total shown
       in a chase panel).
    2. Among those seen about as often as the most-seen one, the biggest text
       wins: a scorebar shows the team score larger than a bowler's figures
       ("McCOY 1-0 (0.1)"), which change just as steadily and were seen one
       frame MORE often than the team score in the WI vs IND test video.
    3. Then the most often seen.
    """
    changing = [s for s in main if s["changes"] > 0] or main
    most = max(s["frames"] for s in changing)
    frequent = [s for s in changing if s["frames"] >= MAIN_FRAMES_SHARE * most]
    return max(frequent, key=lambda s: (s["height"], s["frames"]))


def _group_by_position(candidates: list[ScoreCandidate]) -> list[list[ScoreCandidate]]:
    clusters: list[list[ScoreCandidate]] = []
    for cand in candidates:
        for cluster in clusters:
            if _same_spot(cand.piece.box, _median_box([c.piece.box for c in cluster])):
                cluster.append(cand)
                break
        else:
            clusters.append([cand])
    return clusters


def _describe(cluster: list[ScoreCandidate]) -> dict:
    score_format = _score_format(cluster)
    values = []
    for c in cluster:
        runs, wickets = (c.first, c.second) if score_format == "runs_first" else (c.second, c.first)
        if _valid(runs, wickets):
            values.append((c.ts, runs, wickets))
    values.sort()
    return {
        "cluster": cluster,
        "format": score_format,
        "values": values,
        "height": median(c.piece.box[3] for c in cluster),
        "frames": len({c.ts for c in cluster}),
        "consistency": _consistency(values),
        "changes": sum(a[1:] != b[1:] for a, b in zip(values, values[1:])),
    }


def _score_format(cluster: list[ScoreCandidate]) -> str:
    """runs_first unless the numbers clearly say otherwise ("3/145": 145 can't be wickets)."""
    runs_first = sum(_valid(c.first, c.second) and not _valid(c.second, c.first) for c in cluster)
    wickets_first = sum(_valid(c.second, c.first) and not _valid(c.first, c.second) for c in cluster)
    return "wickets_first" if wickets_first > runs_first else "runs_first"


def _consistency(values: list[tuple[float, int, int]]) -> float:
    """Share of time steps where neither runs nor wickets went down.

    A drop to a low score with 0 wickets is a new innings, not an error.
    """
    steps = list(zip(values, values[1:]))
    if not steps:
        return 1.0
    bad = 0
    for (_, r0, w0), (_, r1, w1) in steps:
        new_innings = r1 < r0 and w1 == 0 and r1 <= INNINGS_RESET_MAX_RUNS
        if (r1 < r0 or w1 < w0) and not new_innings:
            bad += 1
    return 1 - bad / len(steps)


def _agreement(values: list[tuple[float, int, int]], main: list[tuple[float, int, int]]) -> float:
    """Share of `values` that match the main layout's reading closest in time.

    "Match" allows for balls bowled in between: runs within AGREE_RUNS and
    wickets within one.
    """
    if not values or not main:
        return 0.0
    agree = 0
    for ts, runs, wickets in values:
        _, main_runs, main_wickets = min(main, key=lambda v: abs(v[0] - ts))
        agree += abs(runs - main_runs) <= AGREE_RUNS and abs(wickets - main_wickets) <= 1
    return agree / len(values)


def _to_layout(s: dict, frames_by_ts: dict[float, FrameText], frame_size: tuple[int, int]) -> Layout:
    cluster: list[ScoreCandidate] = s["cluster"]
    in_piece = sum(c.overs_in_piece is not None for c in cluster)
    separate = [c for c in cluster if c.overs_piece is not None]

    score_box = _final_box([c.piece for c in cluster], cluster, frames_by_ts, frame_size)
    overs_box = None
    overs_in_score_box = in_piece * 2 >= len(cluster)
    # The linked overs piece can land in more than one place: in the PAK vs
    # ENG test video it is "2.4" in most frames, but just the "/20" total next
    # to it when the overs were missed. Only the most common place counts.
    separate = _most_common_place(separate)
    if not overs_in_score_box and len(separate) * 2 >= len(cluster):
        # The score itself counts as a neighbour here, so the overs box can
        # never grow into the score (beside it, or above/below it).
        overs_box = _final_box([c.overs_piece for c in separate], separate, frames_by_ts,
                               frame_size)
        if overs_box is not None and score_box is not None:
            # The score box must stop where the overs start (and the other way round).
            score_box, overs_box = _split_overlap(score_box, overs_box)

    in_time_order = sorted(cluster, key=lambda c: c.ts)
    examples = tuple(dict.fromkeys(c.piece.text for c in in_time_order))[:5]
    example_ts = in_time_order[len(in_time_order) // 2].ts
    return Layout(score_box, overs_box, overs_in_score_box, s["format"], s["frames"],
                  round(s["consistency"], 3), examples, example_ts)


def _most_common_place(cands: list[ScoreCandidate]) -> list[ScoreCandidate]:
    """The candidates whose overs piece sits in the most common place."""
    groups: list[list[ScoreCandidate]] = []
    for cand in cands:
        for group in groups:
            if _same_spot(cand.overs_piece.box, _median_box([c.overs_piece.box for c in group])):
                group.append(cand)
                break
        else:
            groups.append([cand])
    return max(groups, key=len) if groups else []


# ----------------------------------------------------------------- box maths

def _final_box(pieces: list[TextPiece], cluster: list[ScoreCandidate],
               frames_by_ts: dict[float, FrameText], frame_size: tuple[int, int]) -> Box:
    """Union of the pieces' boxes (glitches removed), plus a margin, without
    reaching into neighbouring text such as a team name."""
    boxes = [p.box for p in pieces]
    med = _median_box(boxes)
    height = med[3]
    limit = OUTLIER_HEIGHTS * height
    keep = [b for b in boxes if all(abs(e - m) <= limit for e, m in zip(_edges(b), _edges(med)))]
    x0 = min(b[0] for b in keep)
    y0 = min(b[1] for b in keep)
    x1 = max(b[0] + b[2] for b in keep)
    y1 = max(b[1] + b[3] for b in keep)

    pad = round(PAD_HEIGHT_FRACTION * height)
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad

    # Neighbours: other text beside, above or below, in the frames where this
    # was found. The box may grow into empty space but never into other text.
    own = set(map(id, pieces))
    for cand, piece in zip(cluster, pieces):
        px0, py0, px1, py1 = _edges(piece.box)
        for other in frames_by_ts[cand.ts].pieces:
            if id(other) in own:
                continue
            ox0, oy0, ox1, oy1 = _edges(other.box)
            if _same_line(piece.box, other.box):
                if ox1 <= px0 + 2:                   # to the left
                    x0 = max(x0, ox1)
                elif ox0 >= px1 - 2:                 # to the right
                    x1 = min(x1, ox0)
            elif _overlap(px0, px1, ox0, ox1) > 0:   # above or below
                # OCR boxes of two lines can overlap a little; never cut into
                # the piece's own box because of that.
                if oy0 + oy1 < py0 + py1:            # above (centre is higher)
                    y0 = max(y0, min(oy1, py0))
                else:                                # below
                    y1 = min(y1, max(oy0, py1))

    width, frame_height = frame_size
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(frame_height, y1)
    return (x0, y0, x1 - x0, y1 - y0)


def _split_overlap(score: Box, overs: Box) -> tuple[Box, Box]:
    """Make the score and overs boxes not overlap, splitting along the side
    where they meet: left/right when they sit on one line ("145-3 | 16.4"),
    top/bottom when the overs are printed above or below the score (the
    WI vs IND test video). Splitting a stacked pair left/right would cut the
    score in half."""
    sx0, sy0, sx1, sy1 = _edges(score)
    ox0, oy0, ox1, oy1 = _edges(overs)
    if _same_line(score, overs):
        if sx0 < ox0 < sx1:          # overs to the right, overlapping
            mid = (sx1 + ox0) // 2
            return (sx0, sy0, mid - sx0, score[3]), (mid, oy0, ox1 - mid, overs[3])
        if ox0 < sx0 < ox1:          # overs to the left, overlapping
            mid = (ox1 + sx0) // 2
            return (mid, sy0, sx1 - mid, score[3]), (ox0, oy0, mid - ox0, overs[3])
        return score, overs
    if sy0 < oy0 < sy1:              # overs below, overlapping
        mid = (sy1 + oy0) // 2
        return (sx0, sy0, score[2], mid - sy0), (ox0, mid, overs[2], oy1 - mid)
    if oy0 < sy0 < oy1:              # overs above, overlapping
        mid = (oy1 + sy0) // 2
        return (sx0, mid, score[2], sy1 - mid), (ox0, oy0, overs[2], mid - oy0)
    return score, overs


def _edges(box: Box) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return x, y, x + w, y + h


def _median_box(boxes: list[Box]) -> Box:
    x0 = median(b[0] for b in boxes)
    y0 = median(b[1] for b in boxes)
    x1 = median(b[0] + b[2] for b in boxes)
    y1 = median(b[1] + b[3] for b in boxes)
    return (round(x0), round(y0), round(x1 - x0), round(y1 - y0))


def _overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def _same_spot(a: Box, b: Box) -> bool:
    """The same place on screen in two frames.

    Overlap alone is not enough: two layouts of one scorebar can overlap by
    more than half and still be 70 px apart (the sample video). Scoreboard
    text keeps one anchor as its digits change - its left edge, right edge
    or centre, depending on the design - so one of those must stay within
    about one text height (roughly a digit and a half).
    """
    if not _same_line(a, b):
        return False
    tolerance = SAME_SPOT_HEIGHTS * min(a[3], b[3])
    left = abs(a[0] - b[0])
    right = abs((a[0] + a[2]) - (b[0] + b[2]))
    centre = abs((2 * a[0] + a[2]) - (2 * b[0] + b[2])) / 2
    return min(left, right, centre) <= tolerance


def _same_line(a: Box, b: Box) -> bool:
    return _overlap(a[1], a[1] + a[3], b[1], b[1] + b[3]) >= 0.5 * min(a[3], b[3])


def _stacked(a: Box, b: Box) -> bool:
    """One above the other: mostly overlapping left to right, not on one line."""
    return (not _same_line(a, b)
            and _overlap(a[0], a[0] + a[2], b[0], b[0] + b[2]) >= 0.5 * min(a[2], b[2]))


def _horizontal_gap(a: Box, b: Box) -> int:
    return max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))


def _vertical_gap(a: Box, b: Box) -> int:
    return max(0, max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3]))
