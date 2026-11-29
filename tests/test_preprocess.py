import numpy as np
import pytest

from boundary_check.preprocess import PAD_PX, enlarge_factor, preprocess


TEXT_ROWS, TEXT_COLS = slice(9, 11), slice(10, 30)


def bar(text_level, background_level, h=20, w=40):
    """A fake crop: a thin 2-px stroke (like a '-') across a background.

    Thin, like a real digit stroke: adaptive thresholding compares each pixel
    with its neighbours, so a big solid block would count as background.
    """
    img = np.full((h, w, 3), background_level, np.uint8)
    img[TEXT_ROWS, TEXT_COLS] = text_level
    return img


def text_is_dark_on_white(out):
    inner = out[PAD_PX:-PAD_PX, PAD_PX:-PAD_PX]
    h, w = inner.shape
    centre = inner[h // 2, w // 2]
    corner = inner[1, 1]
    return centre < 128 and corner > 128


def test_dark_text_on_white_stays_the_same_way_round():
    out = preprocess(bar(text_level=20, background_level=230))
    assert text_is_dark_on_white(out)


def test_white_text_on_blue_is_inverted():
    crop = bar(text_level=240, background_level=0)
    crop[:] = (140, 80, 20)                      # blue-ish background (BGR)
    crop[TEXT_ROWS, TEXT_COLS] = (250, 250, 250)  # white text
    assert text_is_dark_on_white(preprocess(crop))


def test_output_is_upscaled_padded_and_binary():
    out = preprocess(bar(20, 230, h=20, w=40), upscale=3, threshold="otsu")
    assert out.shape == (20 * 3 + 2 * PAD_PX, 40 * 3 + 2 * PAD_PX)
    assert set(np.unique(out)) <= {0, 255}


@pytest.mark.parametrize("crop_height, expected", [
    (25, 3.0),       # a small hand-drawn box: still the full x3
    (35, 75 / 35),   # a bigger auto-found box: only about x2.1
    (50, 1.5),
    (100, 1.0),      # already taller than the target: never shrunk
])
def test_enlarge_factor_with_target_height(crop_height, expected):
    assert enlarge_factor(crop_height, upscale=3, target_height=75) == pytest.approx(expected)


def test_enlarge_factor_without_target_height_is_always_upscale():
    assert enlarge_factor(35, upscale=3, target_height=0) == 3.0


def test_target_height_makes_big_crops_smaller():
    big = bar(20, 230, h=40, w=100)
    out_fixed = preprocess(big, upscale=3)
    out_target = preprocess(big, upscale=3, target_height=75)
    assert out_fixed.shape[0] == 40 * 3 + 2 * PAD_PX
    assert out_target.shape[0] == 75 + 2 * PAD_PX
    # The stroke is still there, dark on a white background
    assert (out_target == 0).any() and out_target[PAD_PX + 1, PAD_PX + 1] == 255


@pytest.mark.parametrize("mode", ["adaptive", "none"])
def test_other_threshold_modes_keep_text_dark(mode):
    assert text_is_dark_on_white(preprocess(bar(20, 230), threshold=mode))


def test_bad_input_raises():
    with pytest.raises(ValueError):
        preprocess(np.zeros((0, 0, 3), np.uint8))
    with pytest.raises(ValueError):
        preprocess(bar(20, 230), threshold="magic")
