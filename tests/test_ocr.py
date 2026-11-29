import sys

import numpy as np
import pytest

from boundary_check.ocr import CachedOcr, EasyOcrEngine, OcrError

SHAPE = (20, 50, 3)   # 1000 pixels, so 1% = 10 pixels


class CountingEngine:
    """Fake OCR: returns 'call N' so each real OCR run is visible."""

    def __init__(self):
        self.calls = 0

    def read(self, img):
        self.calls += 1
        return f"call {self.calls}", 0.9


def flat(level=100):
    return np.full(SHAPE, level, np.uint8)


def with_stroke(pixels, level=100, stroke=255):
    """A flat crop where the first `pixels` pixels are a bright 'digit stroke'."""
    img = flat(level).reshape(-1, 3)
    img[:pixels] = stroke
    return img.reshape(SHAPE)


def make(refresh_seconds=0.0):
    engine = CountingEngine()
    ocr = CachedOcr(engine, preprocess=lambda c: c, change_percent=1.0, pixel_change=40,
                    refresh_seconds=refresh_seconds)
    return ocr, engine


def test_unchanged_crop_reuses_the_cached_text():
    ocr, engine = make()
    assert ocr.read(flat(), 0) == ("call 1", 0.9, True)
    assert ocr.read(flat(), 1) == ("call 1", 0.9, False)
    assert engine.calls == 1
    assert (ocr.calls, ocr.hits) == (2, 1)


def test_noise_on_every_pixel_is_ignored():
    # Compression noise: every pixel moves a little (up to 9), none by more than 40.
    rng = np.random.default_rng(0)
    ocr, engine = make()
    ocr.read(flat(), 0)
    noisy = (flat().astype(int) + rng.integers(-9, 10, SHAPE)).astype(np.uint8)
    _, _, ran = ocr.read(noisy, 1)
    assert not ran and engine.calls == 1


def test_a_new_digit_stroke_runs_ocr():
    ocr, engine = make()
    ocr.read(flat(), 0)
    text, _, ran = ocr.read(with_stroke(50), 1)   # 5% of pixels flip: like a digit change
    assert ran and text == "call 2"


def test_a_change_below_one_percent_is_ignored():
    ocr, engine = make()
    ocr.read(flat(), 0)
    _, _, ran = ocr.read(with_stroke(5), 1)       # 0.5%: a speck, not a digit
    assert not ran


def test_slow_fade_still_triggers_ocr_eventually():
    # Each second brightens by 15 (under 40), but it is compared with the crop
    # that was OCR'd, so the total change (45) is caught.
    ocr, engine = make()
    for t, level in enumerate((100, 115, 130, 145)):
        ocr.read(flat(level), t)
    assert engine.calls == 2     # 100 (first) and 145 (45 away from 100)


def test_safety_refresh_runs_ocr_every_n_seconds():
    ocr, engine = make(refresh_seconds=10)
    ran = [ocr.read(flat(), t)[2] for t in range(0, 25)]
    assert [t for t, r in enumerate(ran) if r] == [0, 10, 20]
    assert ocr.refreshes == 2


def test_refresh_zero_never_forces_ocr():
    ocr, engine = make(refresh_seconds=0)
    for t in range(0, 100):
        ocr.read(flat(), t)
    assert engine.calls == 1 and ocr.refreshes == 0


def test_shape_change_always_runs_ocr():
    ocr, engine = make()
    ocr.read(flat(), 0)
    ocr.read(np.full((12, 50, 3), 100, np.uint8), 1)
    assert engine.calls == 2


class FakeReader:
    """Stands in for easyocr.Reader: records which method was called."""

    def __init__(self):
        self.called = []

    def _result(self, name):
        self.called.append(name)
        # Two pieces, given right-to-left, one below the confidence limit
        return [([[60, 0], [90, 0], [90, 20], [60, 20]], "19.2", 0.9),
                ([[0, 0], [50, 0], [50, 20], [0, 20]], "149-6", 0.8),
                ([[95, 0], [99, 0], [99, 20], [95, 20]], "1", 0.1)]

    def readtext(self, img, **kwargs):
        return self._result("readtext")

    def recognize(self, img, **kwargs):
        return self._result("recognize")


def easyocr_engine(skip_detection):
    # Built without __init__, so no EasyOCR models are loaded in tests.
    engine = EasyOcrEngine.__new__(EasyOcrEngine)
    engine._min_confidence = 0.4
    engine._skip_detection = skip_detection
    engine._reader = FakeReader()
    return engine


def test_skip_detection_reads_the_box_directly():
    engine = easyocr_engine(skip_detection=True)
    text, conf = engine.read(np.zeros((20, 100), np.uint8))
    assert engine._reader.called == ["recognize"]
    assert text == "149-6 19.2" and conf == pytest.approx(0.85)


def test_without_skip_detection_text_is_searched_first():
    engine = easyocr_engine(skip_detection=False)
    assert engine.read(np.zeros((20, 100), np.uint8))[0] == "149-6 19.2"
    assert engine._reader.called == ["readtext"]


def test_easyocr_missing_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "easyocr", None)   # makes `import easyocr` fail
    with pytest.raises(OcrError, match="pip install easyocr"):
        EasyOcrEngine()
