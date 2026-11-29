import numpy as np
import pytest

from boundary_check.config import Broadcaster
from boundary_check.roi import clamp_box, crop, scale_box, video_boxes


def test_scale_box_same_resolution_is_unchanged():
    assert scale_box((10, 20, 30, 40), (1920, 1080), (1920, 1080)) == (10, 20, 30, 40)


def test_scale_box_1080p_to_720p():
    assert scale_box((300, 900, 120, 45), (1920, 1080), (1280, 720)) == (200, 600, 80, 30)


def test_clamp_box_trims_to_frame_and_rejects_outside():
    assert clamp_box((600, 340, 100, 50), 640, 360) == (600, 340, 40, 20)
    assert clamp_box((700, 10, 20, 20), 640, 360) is None


def test_crop_returns_a_copy_of_the_right_pixels():
    frame = np.arange(10 * 20, dtype=np.uint8).reshape(10, 20)
    piece = crop(frame, (5, 2, 3, 4))
    assert piece.shape == (4, 3)
    assert piece[0, 0] == frame[2, 5]
    piece[0, 0] = 255
    assert frame[2, 5] != 255  # changing the crop must not change the frame


def test_crop_outside_frame_raises():
    with pytest.raises(ValueError):
        crop(np.zeros((360, 640, 3), np.uint8), (1000, 10, 50, 20))


def test_video_boxes_scales_both_boxes():
    b = Broadcaster("b", (1920, 1080), score_box=(300, 900, 120, 45), overs_box=(450, 900, 60, 45))
    assert video_boxes(b, 1280, 720) == ((200, 600, 80, 30), (300, 600, 40, 30))


def test_video_boxes_needs_a_score_box():
    with pytest.raises(ValueError):
        video_boxes(Broadcaster("b", (1920, 1080), None, None), 1920, 1080)
