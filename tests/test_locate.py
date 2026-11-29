"""Scoreboard locating, with made-up OCR detections (no OCR needed).

The first scenario copies what EasyOCR returned on the bottom band of the
sample video (4_ball_six.mp4): the score and overs come as one piece of text,
next to team names and a chase panel, in two different layouts.
"""

from boundary_check.locate import FrameText, TextPiece, locate, score_candidates

FRAME = (1328, 744)


def p(x, y, w, h, text, conf=0.9):
    return TextPiece((x, y, w, h), text, conf)


def frame(ts, *pieces):
    return FrameText(ts, tuple(pieces))


# --------------------------------------------- the sample video's scoreboard

def layout_a(ts, score, overs):
    """'ENGv WI | 137-6 19 | WEST INDIES NEED 19 MORE RUNS FROM 6 BALLS'"""
    return frame(ts,
                 p(214, 672, 120, 28, "ENGv WI"),
                 p(350, 670, 158, 30, f"{score} {overs}"),
                 p(578, 676, 130, 22, "WEST INDIES"),
                 p(738, 674, 40, 30, "19"),
                 p(820, 676, 110, 22, "MORE RUNS"),
                 p(1028, 688, 60, 20, "BALLS"),
                 p(212, 704, 260, 22, "ICC WT2O 2016 FINAL"),
                 p(616, 700, 50, 20, "NEED"))


def layout_b(ts, score, overs):
    """'WI | 149-6 19.2 | TOURNAMENT SIXES 312' (a shorter bar, score further left)"""
    return frame(ts,
                 p(220, 672, 50, 28, "WI", conf=0.5),
                 p(280, 670, 158, 30, f"{score} {overs}"),
                 p(540, 682, 200, 24, "TOURNAMENT SIXES"),
                 p(920, 676, 50, 30, "312"),
                 p(212, 704, 260, 22, "ICC WT2O 2016 FINAL"))


def replay(ts):
    return frame(ts, p(28, 646, 90, 24, "NISSAN"), p(0, 520, 80, 20, "AAU4 7", conf=0.13))


SAMPLE_VIDEO = [
    layout_a(3, "137-6", "19"), layout_a(8, "137-6", "19"), layout_a(15, "137-6", "19"),
    layout_b(24, "137-6", "19"), replay(30),
    layout_a(40, "143-6", "19.1"), layout_a(45, "143-6", "19.1"), layout_b(50, "149-6", "19.2"),
    replay(60), layout_a(75, "149-6", "19.2"), layout_a(90, "155-6", "19.3"),
    replay(105), layout_a(115, "155-6", "19.3"), replay(130), layout_a(145, "155-6", "19.3"),
    layout_a(160, "161-6", "19.4"), layout_b(166, "161-6", "19.4"),
]


def test_sample_video_finds_both_layouts():
    result = locate(SAMPLE_VIDEO, FRAME)
    assert result.found
    assert len(result.layouts) == 2
    main, other = result.layouts

    # Main layout A: the "137-6 19" piece, overs inside the same box
    assert main.overs_in_score_box and main.overs_box is None
    assert main.score_format == "runs_first"
    assert main.frames_seen == 10
    x, y, w, h = main.score_box
    assert 334 <= x <= 350             # margin added, but not into "ENGv WI" (ends at 334)
    assert x + w >= 508 and y <= 670 and y + h >= 700

    # Second layout B, further left, after "WI" (ends at 270)
    assert other.frames_seen == 3
    assert 270 <= other.score_box[0] <= 280
    assert other.overs_in_score_box


def test_overlapping_layouts_are_kept_apart():
    # Layout A's piece (350-508) and layout B's (280-438) overlap by 88 px,
    # more than half their width, but are 70 px apart: two different places.
    result = locate(SAMPLE_VIDEO, FRAME)
    a, b = result.layouts
    assert a.score_box[0] - b.score_box[0] >= 60


def test_growing_text_stays_one_spot():
    # Left-aligned "19" -> "19.2" grows to the right; right-aligned "99-6" ->
    # "100-6" grows to the left. Each stays one place.
    frames = [frame(0, p(100, 650, 120, 30, "137-6 19")), frame(10, p(100, 650, 158, 30, "143-6 19.1")),
              frame(20, p(100, 650, 158, 30, "149-6 19.2"))]
    assert len(locate(frames, FRAME).layouts) == 1
    frames = [frame(0, p(140, 650, 60, 30, "99-6")), frame(10, p(122, 650, 78, 30, "100-6")),
              frame(20, p(122, 650, 78, 30, "104-6"))]
    assert len(locate(frames, FRAME).layouts) == 1


def test_distractors_are_not_candidates():
    # Runs needed ("19"), tournament sixes ("312"), the ad and the title are not scores
    texts = [c.piece.text for f in SAMPLE_VIDEO for c in score_candidates(f)]
    assert all("-" in t for t in texts)


def test_bowler_figures_run_rates_and_dates_are_not_scores():
    f = frame(0, p(0, 600, 200, 30, "Stokes 2.4-0-31-1"), p(300, 600, 100, 30, "CRR 7.21"),
              p(500, 600, 100, 30, "29/11/2026"), p(700, 600, 60, 30, "312"),
              p(800, 600, 120, 30, "Target 162"))
    assert score_candidates(f) == []
    result = locate([f], FRAME)
    assert not result.found and "No score-like text" in result.message


# ------------------------------------------------------ other scoreboard designs

def separate_overs_frame(ts, score, overs):
    """'PAK 145-3 | 16.4 OV | RRR 8.2' - overs in their own piece"""
    return frame(ts,
                 p(40, 650, 60, 30, "PAK"),
                 p(110, 650, 80, 30, score),
                 p(210, 650, 70, 30, f"{overs} OV"),
                 p(600, 650, 80, 30, "RRR 8.2"))


def test_separate_overs_piece_gets_its_own_box():
    frames = [separate_overs_frame(t, s, o) for t, s, o in
              ((0, "145-3", "16.3"), (30, "145-3", "16.4"), (60, "149-3", "16.5"), (90, "149-3", "17.0"))]
    result = locate(frames, FRAME)
    layout = result.layouts[0]
    assert not layout.overs_in_score_box
    assert layout.overs_box is not None
    sx, _, sw, _ = layout.score_box
    ox, _, ow, _ = layout.overs_box
    assert sx >= 100 and sx + sw <= ox            # score box stops where the overs start
    assert 200 <= ox <= 210 and ox + ow <= 600    # overs box does not reach "RRR 8.2"


def test_wickets_first_format():
    frames = [frame(t, p(100, 650, 80, 30, s)) for t, s in
              ((0, "3/145"), (20, "3/149"), (40, "4/149"), (60, "4/155"))]
    assert locate(frames, FRAME).layouts[0].score_format == "wickets_first"


def test_changing_score_beats_a_static_total_seen_more_often():
    # A chase panel shows the first-innings total "ENG 160-7" in every frame;
    # the live score is seen in fewer frames but changes.
    frames = []
    for i, ts in enumerate(range(0, 100, 10)):
        pieces = [p(800, 650, 100, 30, "ENG 160-7")]
        if i % 3 != 2:
            pieces.append(p(100, 650, 80, 30, f"{130 + i * 2}-5"))
        frames.append(frame(ts, *pieces))
    result = locate(frames, FRAME)
    assert result.layouts[0].score_box[0] < 200          # the live score
    # The static total can't be a second layout: merged with the live score in
    # time order, the score would go backwards (160 -> 132).
    assert len(result.layouts) == 1


def test_bowler_figures_panel_is_not_a_second_layout():
    # Found in the real sample video: a bowler panel "0-29 2.2" (0 wickets for
    # 29 runs in 2.2 overs) is score-shaped, steady and rising, but does not
    # match the main score at the same moment.
    frames = list(SAMPLE_VIDEO)
    frames += [frame(120, p(1020, 664, 100, 36, "0-29 2.2")),
               frame(125, p(1020, 664, 100, 36, "0-35 2.3"))]
    result = locate(frames, FRAME)
    assert all(layout.score_box[0] < 900 for layout in result.layouts)


def test_box_stops_at_text_above_and_below():
    # The title line below starts inside the score piece's margin.
    frames = [frame(t, p(350, 670, 158, 30, s), p(212, 702, 260, 22, "ICC WT2O 2016 FINAL"),
                    p(300, 640, 200, 26, "follow @icc"))
              for t, s in ((0, "137-6 19"), (10, "143-6 19.1"), (20, "149-6 19.2"))]
    x, y, w, h = locate(frames, FRAME).layouts[0].score_box
    assert y >= 666 and y + h <= 702        # not into the lines above (ends 666) or below


def test_an_occasional_misread_is_tolerated():
    values = ["100-2", "104-2", "110-2", "10-2", "116-2", "117-2", "121-3", "125-3", "126-3", "130-3"]
    frames = [frame(t * 10, p(100, 650, 80, 30, s)) for t, s in enumerate(values)]
    result = locate(frames, FRAME)
    assert result.found and result.layouts[0].consistency >= 0.8


def test_new_innings_is_not_counted_as_going_backwards():
    values = ["170-6", "176-7", "180-8", "0-0", "6-0", "12-1"]
    frames = [frame(t * 10, p(100, 650, 80, 30, s)) for t, s in enumerate(values)]
    assert locate(frames, FRAME).layouts[0].consistency == 1.0


def test_numbers_that_jump_around_are_rejected():
    # Score-shaped, steady position, but not a score (goes up and down)
    values = ["12-3", "4-1", "15-2", "3-0", "18-4", "7-2"]
    frames = [frame(t * 10, p(100, 650, 60, 30, s)) for t, s in enumerate(values)]
    result = locate(frames, FRAME)
    assert not result.found and "never steadily" in result.message


def test_glitched_piece_does_not_stretch_the_box():
    # In one frame OCR merges the team name into the score piece ("WI 149-6 19.2")
    frames = [layout_b(t, "149-6", "19.2") for t in (0, 10, 20, 30)]
    frames.append(frame(40, p(222, 670, 216, 30, "WI 149-6 19.2")))
    layout = locate(frames, FRAME).layouts[0]
    assert layout.score_box[0] >= 270       # still starts after "WI"


def test_too_few_sightings_is_not_enough():
    frames = [frame(0, p(100, 650, 80, 30, "145-3")), frame(10, p(100, 650, 80, 30, "149-3")),
              frame(20), frame(30)]
    result = locate(frames, FRAME)
    assert not result.found
    assert result.frames_searched == 4 and result.frames_with_score == 2
