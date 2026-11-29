import csv

import pytest

from boundary_check.__main__ import main
from boundary_check.classify import FOUR, NO_BOUNDARY, SIX
from boundary_check.evaluate import (EvaluationError, evaluate_files, evaluate_rows, format_report,
                                     legal_balls, pred_position, truth_position)


def pred(innings, over, label):
    return {"innings": str(innings), "over": over, "label": label}


def truth(innings, over, label, is_extra=0):
    return {"innings": str(innings), "over": over, "is_extra": str(is_extra), "label": label}


FOUR_SIXES_TRUTH = [truth(2, f"19.{b}", SIX) for b in (1, 2, 3, 4)]


# ------------------------------------------------------------- ball positions

def test_scoreboard_and_commentary_numbering_line_up():
    assert legal_balls("16.4") == 100
    # 6th ball of over 17: scoreboard shows 17.0, commentary says 16.6
    assert pred_position("17.0") == truth_position("16.6", False) == (102, False)
    assert pred_position("17") == (102, False)
    # A wide between 16.3 and 16.4: scoreboard row "16.3+", commentary lists it as "16.4"
    assert pred_position("16.3+") == truth_position("16.4", True) == (99, True)


# ------------------------------------------------------------------- metrics

def test_perfect_predictions():
    result = evaluate_rows([pred(2, f"19.{b}", SIX) for b in (1, 2, 3, 4)], FOUR_SIXES_TRUTH)
    assert (result.tp, result.fp, result.fn) == (4, 0, 0)
    assert result.macro[2] == 1.0 and result.accuracy == 1.0
    assert result.labels_used == (SIX,)


def test_missed_six_and_six_called_four():
    preds = [pred(2, "19.1", SIX), pred(2, "19.2", NO_BOUNDARY),
             pred(2, "19.3", FOUR), pred(2, "19.4", SIX)]
    result = evaluate_rows(preds, FOUR_SIXES_TRUTH)
    assert (result.tp, result.fp, result.fn) == (2, 1, 2)
    assert result.event_precision == pytest.approx(2 / 3)
    assert result.event_recall == pytest.approx(0.5)
    # rows = truth SIX, FOUR, NO BOUNDARY; columns = predicted
    assert result.confusion == [[2, 1, 1], [0, 0, 0], [0, 0, 0]]
    six = result.per_class[SIX]
    assert (six.precision, six.recall, six.support) == (1.0, 0.5, 4)


def test_extras_are_matched_in_order():
    truth_rows = [truth(1, "16.3", NO_BOUNDARY), truth(1, "16.4", NO_BOUNDARY, is_extra=1),
                  truth(1, "16.4", SIX, is_extra=1), truth(1, "16.4", FOUR)]
    pred_rows = [pred(1, "16.3", NO_BOUNDARY), pred(1, "16.3+", NO_BOUNDARY),
                 pred(1, "16.3+", SIX), pred(1, "16.4", FOUR)]
    result = evaluate_rows(pred_rows, truth_rows)
    assert len(result.pairs) == 4 and result.only_in_pred == result.only_in_truth == 0
    assert (result.tp, result.fp, result.fn) == (2, 0, 0)


def test_only_the_stretch_both_files_cover_is_scored():
    # Truth has the whole last two overs, the video only shows 19.1 to 19.4
    truth_rows = [truth(2, f"{o}.{b}", FOUR if (o, b) == (18, 2) else NO_BOUNDARY)
                  for o in (18,) for b in range(1, 7)] + FOUR_SIXES_TRUTH
    result = evaluate_rows([pred(2, f"19.{b}", SIX) for b in (1, 2, 3, 4)], truth_rows)
    assert len(result.pairs) == 4
    assert result.truth_outside == 6       # over 18, including its FOUR, is not charged
    assert result.fn == 0


def test_ball_missing_from_predictions_counts_as_missed():
    preds = [pred(2, "19.1", SIX), pred(2, "19.2", SIX), pred(2, "19.4", SIX)]   # 19.3 missing
    result = evaluate_rows(preds, FOUR_SIXES_TRUTH)
    assert result.only_in_truth == 1
    assert (result.tp, result.fn) == (3, 1)


def test_predictions_without_overs_compare_totals_only():
    result = evaluate_rows([pred(1, "", SIX), pred(1, "", FOUR)], FOUR_SIXES_TRUTH)
    assert not result.per_ball
    assert (result.pred_counts[SIX], result.truth_counts[SIX]) == (1, 4)
    assert "Totals only" in format_report(result, "p", "t")


def test_duplicate_ball_is_an_error():
    with pytest.raises(EvaluationError, match="appears twice"):
        evaluate_rows([pred(1, "1.1", SIX)], [truth(1, "1.1", SIX), truth(1, "1.1", FOUR)])


# ---------------------------------------------------------------------- files

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_bad_files_give_clear_errors(tmp_path):
    good_truth = write_csv(tmp_path / "t.csv", FOUR_SIXES_TRUTH)
    with pytest.raises(EvaluationError, match="not found"):
        evaluate_files(tmp_path / "nope.csv", good_truth)
    bad_label = write_csv(tmp_path / "p.csv", [pred(2, "19.1", "SIXER")])
    with pytest.raises(EvaluationError, match="unknown label"):
        evaluate_files(bad_label, good_truth)
    no_column = write_csv(tmp_path / "t2.csv", [{"innings": "2", "over": "19.1", "label": SIX}])
    with pytest.raises(EvaluationError, match="is_extra"):
        evaluate_files(bad_label, no_column)


def test_cli_writes_report_with_run_summary(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pred_csv = write_csv(run_dir / "balls.csv", [pred(2, f"19.{b}", SIX) for b in (1, 2, 3, 4)])
    (run_dir / "summary.txt").write_text("Score parse rate: 150/173 (86.7%)\n", encoding="utf-8")
    truth_csv = write_csv(tmp_path / "truth.csv", FOUR_SIXES_TRUTH)
    out = tmp_path / "eval.txt"

    assert main(["evaluate", "--pred", str(pred_csv), "--truth", str(truth_csv), "--out", str(out)]) == 0
    report = out.read_text(encoding="utf-8")
    assert "Macro F1: 1.000" in report
    assert "true positives 4, false positives 0, false negatives 0" in report
    assert "Score parse rate: 150/173" in report
