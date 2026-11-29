from tools.calibrate_roi import display_zoom, parse_box_text, unzoom_box


def test_display_zoom():
    assert display_zoom(640) == 2
    assert display_zoom(1920) == 1


def test_unzoom_box_rounds_outwards():
    assert unzoom_box((20, 40, 60, 30), 2) == (10, 20, 30, 15)
    # 21..80 on screen covers original pixels 10..40, so nothing is cut off
    assert unzoom_box((21, 41, 59, 29), 2) == (10, 20, 30, 15)
    assert unzoom_box((5, 5, 10, 10), 1) == (5, 5, 10, 10)


def test_parse_box_text():
    assert parse_box_text("100 50 80 30") == (100, 50, 80, 30)
    assert parse_box_text("[100, 50, 80, 30]") == (100, 50, 80, 30)
    assert parse_box_text("100 50 80") is None
    assert parse_box_text("100 50 0 30") is None
    assert parse_box_text("-1 50 10 30") is None
