"""Video tests use a small synthetic clip written on the fly.

Each frame shows its own frame number in binary as 8 vertical stripes
(white = 1, black = 0), so a test can check that the sampler returned exactly
the frame it claims to. Pure black and white survives video compression;
fine grey levels do not.
"""

import cv2
import numpy as np
import pytest

from boundary_check.video import VideoError, probe, read_frame_at, sample_frames

FPS = 25
SECONDS = 4
BITS = 8
STRIPE = 8  # pixels per stripe, so the frame is 64 px wide


def encode(n):
    frame = np.zeros((48, BITS * STRIPE, 3), np.uint8)
    for bit in range(BITS):
        if n >> bit & 1:
            frame[:, bit * STRIPE:(bit + 1) * STRIPE] = 255
    return frame


def frame_number(frame):
    # Read the middle of each stripe, away from compression blur at the edges.
    return sum(1 << bit for bit in range(BITS)
               if frame[:, bit * STRIPE + 2:(bit + 1) * STRIPE - 2].mean() > 127)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (BITS * STRIPE, 48))
    assert writer.isOpened(), "OpenCV cannot write MJPG video on this machine"
    for n in range(FPS * SECONDS):
        writer.write(encode(n))
    writer.release()
    return path


def test_encoding_round_trips_without_compression():
    assert all(frame_number(encode(n)) == n for n in range(FPS * SECONDS))


def test_probe(clip):
    info = probe(clip)
    assert (info.width, info.height, info.fps) == (64, 48, FPS)
    assert info.frame_count == FPS * SECONDS
    assert info.duration_sec == SECONDS


def test_one_frame_per_second_with_correct_timestamps(clip):
    samples = list(sample_frames(clip, every_seconds=1.0))
    assert [idx for idx, _, _ in samples] == [0, 25, 50, 75]
    assert [ts for _, ts, _ in samples] == [0.0, 1.0, 2.0, 3.0]
    assert [frame_number(f) for _, _, f in samples] == [0, 25, 50, 75]


def test_start_and_end(clip):
    samples = list(sample_frames(clip, every_seconds=1.0, start_sec=1.0, end_sec=2.5))
    assert [ts for _, ts, _ in samples] == [1.0, 2.0]
    assert [frame_number(f) for _, _, f in samples] == [25, 50]


def test_read_frame_at(clip):
    assert frame_number(read_frame_at(clip, 2.0)) == 50
    with pytest.raises(VideoError):
        read_frame_at(clip, 99)


def test_missing_video_raises(tmp_path):
    with pytest.raises(VideoError):
        probe(tmp_path / "nope.mp4")
