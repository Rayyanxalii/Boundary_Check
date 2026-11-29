"""Compare predicted balls with ground truth (spec section 7.2).

Matching balls between the two files needs care, because they number balls differently:
- The scoreboard (predictions) shows the overs *after* a ball: the 6th ball
  of over 17 appears as "17.0". An extra is named after the last legal ball
  before it, plus "+": "16.3+".
- Ball-by-ball commentary (truth) names the ball itself: that 6th ball is
  "16.6". An extra carries the number of the legal ball that follows it, so a
  wide between 16.3 and 16.4 is listed as "16.4".
Both are turned into a key (innings, legal balls bowled so far, extra number):
"17.0" and "16.6" both become (i, 102, 0), and "16.3+" and the wide "16.4"
both become (i, 99, 1).

The metrics are written out in plain Python (no scikit-learn needed). They
follow scikit-learn's defaults: a class that is never predicted gets a
precision of 0, and the macro average covers every label that appears in
either file.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .classify import FOUR, NO_BOUNDARY, SIX

LABELS = (SIX, FOUR, NO_BOUNDARY)
BOUNDARIES = (SIX, FOUR)

# Guntuboina et al. 2021, Table 3, cricket (all event types together)
PAPER_BASELINE = {"precision": 0.971, "recall": 0.944, "f1": 0.957}

Key = tuple[int, int, int]   # (innings, legal balls bowled so far, extra number; 0 = legal ball)


class EvaluationError(ValueError):
    """An input file is missing, has the wrong columns, or has bad values."""


@dataclass
class ClassScores:
    precision: float
    recall: float
    f1: float
    support: int     # number of truth rows with this label


@dataclass
class EvalResult:
    per_ball: bool                                   # False when predictions have no overs
    pairs: list[tuple[Key, str, str]] = field(default_factory=list)  # (key, truth, predicted)
    only_in_pred: int = 0          # inside the shared range, missing from truth
    only_in_truth: int = 0         # inside the shared range, missing from predictions
    pred_outside: int = 0          # outside the range both files cover
    truth_outside: int = 0
    per_class: dict[str, ClassScores] = field(default_factory=dict)
    macro: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accuracy: float = 0.0
    labels_used: tuple[str, ...] = ()
    confusion: list[list[int]] = field(default_factory=list)   # rows = truth, columns = predicted
    tp: int = 0
    fp: int = 0
    fn: int = 0
    pred_counts: Counter = field(default_factory=Counter)
    truth_counts: Counter = field(default_factory=Counter)

    @property
    def event_precision(self) -> float:
        return _div(self.tp, self.tp + self.fp)

    @property
    def event_recall(self) -> float:
        return _div(self.tp, self.tp + self.fn)

    @property
    def event_f1(self) -> float:
        return _f1(self.event_precision, self.event_recall)


# ------------------------------------------------------------- ball positions

def legal_balls(over_text: str) -> int:
    """'16.4' -> 100 legal balls bowled (16 overs x 6 + 4)."""
    over, _, ball = over_text.strip().partition(".")
    if not over.isdigit() or (ball and not ball.isdigit()):
        raise ValueError(f"not an over number: {over_text!r}")
    return int(over) * 6 + (int(ball) if ball else 0)


def pred_position(over_text: str) -> tuple[int, bool]:
    """Scoreboard naming: '16.4' -> (100, legal); '16.3+' -> (99, extra after ball 99)."""
    if over_text.endswith("+"):
        return legal_balls(over_text[:-1]), True
    return legal_balls(over_text), False


def truth_position(over_text: str, is_extra: bool) -> tuple[int, bool]:
    """Commentary naming: '16.4' -> (100, legal); an extra listed as '16.4' -> (99, extra)."""
    balls = legal_balls(over_text)
    return (balls - 1, True) if is_extra else (balls, False)


def keyed_labels(rows: list[tuple[int, int, bool, str]], source: str) -> dict[Key, str]:
    """rows: (innings, balls, is_extra, label) in time order -> {key: label}.

    Extras after the same legal ball are numbered 1, 2, ... in order.
    """
    keyed: dict[Key, str] = {}
    extra_count: Counter = Counter()
    for innings, balls, is_extra, label in rows:
        if is_extra:
            extra_count[(innings, balls)] += 1
            key = (innings, balls, extra_count[(innings, balls)])
        else:
            key = (innings, balls, 0)
        if key in keyed:
            raise EvaluationError(f"{source}: ball {_key_text(key)} appears twice")
        keyed[key] = label
    return keyed


# ---------------------------------------------------------------------- metrics

def classification_scores(y_true: list[str], y_pred: list[str], labels: tuple[str, ...]
                          ) -> tuple[dict[str, ClassScores], tuple[float, float, float], float]:
    per_class = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        predicted = sum(p == label for p in y_pred)
        actual = sum(t == label for t in y_true)
        precision, recall = _div(tp, predicted), _div(tp, actual)
        per_class[label] = ClassScores(precision, recall, _f1(precision, recall), actual)
    n = len(labels)
    macro = (sum(s.precision for s in per_class.values()) / n if n else 0.0,
             sum(s.recall for s in per_class.values()) / n if n else 0.0,
             sum(s.f1 for s in per_class.values()) / n if n else 0.0)
    accuracy = _div(sum(t == p for t, p in zip(y_true, y_pred)), len(y_true))
    return per_class, macro, accuracy


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: tuple[str, ...]) -> list[list[int]]:
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        matrix[index[t]][index[p]] += 1
    return matrix


# ------------------------------------------------------------------- evaluation

def evaluate_rows(pred_rows: list[dict], truth_rows: list[dict]) -> EvalResult:
    """pred_rows: balls.csv rows. truth_rows: rows with innings, over, is_extra, label."""
    pred_counts = Counter(r["label"] for r in pred_rows)
    truth_counts = Counter(r["label"] for r in truth_rows)

    # Without an overs box the predictions have no ball numbers, so only the
    # totals can be compared.
    if pred_rows and all(not r["over"] for r in pred_rows):
        return EvalResult(per_ball=False, pred_counts=pred_counts, truth_counts=truth_counts)

    try:
        pred = keyed_labels([(int(r["innings"]), *pred_position(r["over"]), r["label"])
                             for r in pred_rows], "predictions")
        truth = keyed_labels([(int(r["innings"]), *truth_position(r["over"], _truthy(r["is_extra"])),
                               r["label"]) for r in truth_rows], "truth")
    except ValueError as exc:
        if isinstance(exc, EvaluationError):
            raise
        raise EvaluationError(f"Bad over or innings value: {exc}") from exc

    # Only compare the stretch of each innings that both files cover: a video
    # of part of a match should not be charged for balls it never showed.
    in_range = _shared_ranges(pred, truth)
    shared = lambda key: key[0] in in_range and in_range[key[0]][0] <= key[1] <= in_range[key[0]][1]

    result = EvalResult(per_ball=True, pred_counts=pred_counts, truth_counts=truth_counts)
    result.pred_outside = sum(not shared(k) for k in pred)
    result.truth_outside = sum(not shared(k) for k in truth)

    keys = sorted(k for k in set(pred) | set(truth) if shared(k))
    for key in keys:
        # A ball missing on one side counts as NO BOUNDARY there, so a missed
        # boundary is still a false negative (and an invented one a false positive).
        result.pairs.append((key, truth.get(key, NO_BOUNDARY), pred.get(key, NO_BOUNDARY)))
        result.only_in_pred += key not in truth
        result.only_in_truth += key not in pred

    y_true = [t for _, t, _ in result.pairs]
    y_pred = [p for _, _, p in result.pairs]
    result.labels_used = tuple(label for label in LABELS if label in y_true or label in y_pred)
    result.per_class, result.macro, result.accuracy = classification_scores(
        y_true, y_pred, result.labels_used)
    result.confusion = confusion_matrix(y_true, y_pred, LABELS)

    # Boundary events, counted like Table 3 of the paper. Calling a SIX a FOUR
    # is both a false positive (the FOUR) and a false negative (the SIX).
    for _, t, p in result.pairs:
        if t in BOUNDARIES and p == t:
            result.tp += 1
            continue
        result.fn += t in BOUNDARIES
        result.fp += p in BOUNDARIES
    return result


def evaluate_files(pred_path: Path, truth_path: Path) -> EvalResult:
    pred_rows = _read_csv(pred_path, ["innings", "over", "label"], "Predictions")
    truth_rows = _read_csv(truth_path, ["innings", "over", "is_extra", "label"], "Ground truth")
    for rows, name in ((pred_rows, "Predictions"), (truth_rows, "Ground truth")):
        bad = {r["label"] for r in rows} - set(LABELS)
        if bad:
            raise EvaluationError(f"{name}: unknown label(s) {sorted(bad)}; expected {list(LABELS)}")
    return evaluate_rows(pred_rows, truth_rows)


def format_report(result: EvalResult, pred_path: Path, truth_path: Path,
                  run_summary: str | None = None) -> str:
    lines = ["Boundary check evaluation", "=" * 25,
             f"Predictions:  {pred_path}", f"Ground truth: {truth_path}", ""]

    if not result.per_ball:
        lines += ["The predictions have no over numbers (no overs box), so balls cannot be",
                  "matched one by one. Totals only:",
                  f"  SIX:  predicted {result.pred_counts[SIX]}, truth {result.truth_counts[SIX]}",
                  f"  FOUR: predicted {result.pred_counts[FOUR]}, truth {result.truth_counts[FOUR]}"]
        return _with_summary(lines, run_summary)

    lines += [
        "Coverage",
        f"  balls compared: {len(result.pairs)}",
        f"  only in predictions: {result.only_in_pred}   only in truth: {result.only_in_truth}"
        "   (counted as NO BOUNDARY on the missing side)",
        f"  outside the range both files cover: predictions {result.pred_outside}, "
        f"truth {result.truth_outside} (not scored)",
        "",
        f"Macro F1: {result.macro[2]:.3f}   (main score: plain accuracy looks high because "
        "most balls are NO BOUNDARY)",
        f"Accuracy: {result.accuracy:.3f}",
        "",
        f"  {'label':<12} {'precision':>9} {'recall':>7} {'f1':>6} {'support':>8}",
    ]
    for label in result.labels_used:
        s = result.per_class[label]
        lines.append(f"  {label:<12} {s.precision:>9.3f} {s.recall:>7.3f} {s.f1:>6.3f} {s.support:>8}")
    lines.append(f"  {'macro avg':<12} {result.macro[0]:>9.3f} {result.macro[1]:>7.3f} "
                 f"{result.macro[2]:>6.3f} {len(result.pairs):>8}")

    lines += ["", "Confusion matrix (rows = truth, columns = predicted)",
              "  " + " " * 12 + "".join(f"{label:>13}" for label in LABELS)]
    for label, row in zip(LABELS, result.confusion):
        lines.append(f"  {label:<12}" + "".join(f"{n:>13}" for n in row))

    lines += ["", "Boundary events (SIX and FOUR), in the format of Guntuboina et al. Table 3",
              f"  true positives {result.tp}, false positives {result.fp}, false negatives {result.fn}",
              f"  precision {result.event_precision:.3f}, recall {result.event_recall:.3f}, "
              f"F1 {result.event_f1:.3f}",
              f"  paper (all cricket event types): precision {PAPER_BASELINE['precision']}, "
              f"recall {PAPER_BASELINE['recall']}, F1 {PAPER_BASELINE['f1']}"]

    errors = [(k, t, p) for k, t, p in result.pairs if t != p]
    if errors:
        lines += ["", "Mismatched balls (truth -> predicted)"]
        lines += [f"  {_key_text(k)}: {t} -> {p}" for k, t, p in errors[:50]]
        if len(errors) > 50:
            lines.append(f"  ... and {len(errors) - 50} more")
    return _with_summary(lines, run_summary)


# ---------------------------------------------------------------------- helpers

def _shared_ranges(pred: dict[Key, str], truth: dict[Key, str]) -> dict[int, tuple[int, int]]:
    ranges = {}
    for innings in {k[0] for k in pred} & {k[0] for k in truth}:
        p = [k[1] for k in pred if k[0] == innings]
        t = [k[1] for k in truth if k[0] == innings]
        low, high = max(min(p), min(t)), min(max(p), max(t))
        if low <= high:
            ranges[innings] = (low, high)
    return ranges


def _read_csv(path: Path, required: list[str], name: str) -> list[dict]:
    if not path.is_file():
        raise EvaluationError(f"{name} file not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise EvaluationError(f"{name} file {path} is missing column(s): {sorted(missing)}")
        return list(reader)


def _with_summary(lines: list[str], run_summary: str | None) -> str:
    if run_summary:
        lines += ["", "Run summary (from summary.txt: parse rate, run time)", "-" * 52,
                  run_summary.rstrip()]
    return "\n".join(lines) + "\n"


def _key_text(key: Key) -> str:
    innings, balls, extra = key
    over, ball = divmod(balls, 6)
    return f"innings {innings}, {over}.{ball}" + (f" + extra {extra}" if extra else "")


def _truthy(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes")


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _f1(precision: float, recall: float) -> float:
    return _div(2 * precision * recall, precision + recall)
