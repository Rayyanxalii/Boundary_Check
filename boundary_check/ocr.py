"""OCR behind one small interface (spec section 6.4).

Both engines are imported only when one is created, so the rest of the module
(and every test) works without EasyOCR or Tesseract installed.
"""

from __future__ import annotations

import warnings
from statistics import mean
from typing import Callable, Protocol

import cv2
import numpy as np

from .config import Settings

# Only characters a score or overs counter can contain. Restricting OCR to
# these stops it from reading an "O" for a 0 in the first place. The space
# matters when one box holds both score and overs ("137-6 19.2"): without it
# the two would run together as "137-619.2".
ALLOWLIST = "0123456789-/.() "
TESSERACT_WHITELIST = "0123456789-/.()"   # Tesseract keeps word spaces by itself


class OcrError(RuntimeError):
    """The OCR engine is missing or cannot start."""


class OcrEngine(Protocol):
    def read(self, img: np.ndarray) -> tuple[str, float]:
        """Return (text, confidence from 0 to 1). Empty text means nothing was read."""
        ...


class TextDetector(Protocol):
    def detect(self, img: np.ndarray) -> list[tuple[tuple[int, int, int, int], str, float]]:
        """Find all text in an image: a list of ((x, y, w, h), text, confidence)."""
        ...


class EasyOcrEngine:
    def __init__(self, min_confidence: float = 0.4, skip_detection: bool = False) -> None:
        # On a CPU, PyTorch warns about pinned memory (no GPU to pin for) and a
        # deprecated function inside EasyOCR's model. Neither is something this
        # project can act on, and in PowerShell they look like errors, so hide
        # exactly those two messages.
        warnings.filterwarnings("ignore", message=".*pin_memory.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*", category=UserWarning)
        try:
            import easyocr
            import torch
        except ImportError as exc:
            raise OcrError("EasyOCR is not installed. Install it with:\n"
                           "  .\\.venv\\Scripts\\python.exe -m pip install easyocr") from exc
        self._min_confidence = min_confidence
        self._skip_detection = skip_detection
        # Loading the models takes seconds, so this is done once per run.
        self._reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)

    def read(self, img: np.ndarray) -> tuple[str, float]:
        if self._skip_detection:
            # readtext() first searches the image for text (the slow part),
            # then reads what it found. The box we pass already IS the text,
            # so recognize() reads the whole image as one line directly.
            results = self._reader.recognize(img, allowlist=ALLOWLIST, detail=1, paragraph=False)
        else:
            results = self._reader.readtext(img, allowlist=ALLOWLIST, detail=1, paragraph=False)
        kept = [(box, text, conf) for box, text, conf in results if conf >= self._min_confidence]
        if not kept:
            return "", 0.0
        # EasyOCR may split "145-3" into pieces; put them back in left-to-right
        # order. Joined with a space: the parsers remove spaces inside a number,
        # but need the one between score and overs.
        kept.sort(key=lambda r: min(point[0] for point in r[0]))
        return " ".join(text for _, text, _ in kept), float(mean(conf for _, _, conf in kept))

    def detect(self, img: np.ndarray) -> list[tuple[tuple[int, int, int, int], str, float]]:
        # No allowlist here: team names and labels must come out as letters,
        # or they would turn into digit strings that look like scores.
        results = self._reader.readtext(img, detail=1, paragraph=False)
        found = []
        for quad, text, conf in results:
            xs = [point[0] for point in quad]
            ys = [point[1] for point in quad]
            x0, y0 = int(min(xs)), int(min(ys))
            found.append(((x0, y0, int(max(xs)) - x0, int(max(ys)) - y0), text, float(conf)))
        return found


class TesseractEngine:
    # --psm 7: treat the image as a single line of text
    CONFIG = f"--psm 7 -c tessedit_char_whitelist={TESSERACT_WHITELIST}"

    def __init__(self) -> None:
        try:
            import pytesseract
        except ImportError as exc:
            raise OcrError("pytesseract is not installed. Install it with:\n"
                           "  .\\.venv\\Scripts\\python.exe -m pip install pytesseract") from exc
        try:
            pytesseract.get_tesseract_version()
        except pytesseract.TesseractNotFoundError as exc:
            raise OcrError("The Tesseract program is not installed or not on PATH. On Windows, "
                           "install it from https://github.com/UB-Mannheim/tesseract/wiki") from exc
        self._tess = pytesseract

    def read(self, img: np.ndarray) -> tuple[str, float]:
        data = self._tess.image_to_data(img, config=self.CONFIG, output_type=self._tess.Output.DICT)
        # conf is -1 for layout rows that hold no text
        words = [(text.strip(), float(conf)) for text, conf in zip(data["text"], data["conf"])
                 if text.strip() and float(conf) >= 0]
        if not words:
            return "", 0.0
        return " ".join(t for t, _ in words), mean(c for _, c in words) / 100


def make_engine(settings: Settings) -> OcrEngine:
    if settings.ocr_engine == "easyocr":
        return EasyOcrEngine(settings.ocr_min_confidence, settings.ocr_skip_detection)
    if settings.ocr_engine == "tesseract":
        return TesseractEngine()
    raise OcrError(f"Unknown OCR engine: {settings.ocr_engine!r}")


class CachedOcr:
    """Skip OCR when a box's pixels have not really changed.

    The scoreboard is static most of the time, so most seconds can reuse the
    last result. One instance per box (score, overs).

    "Really changed" = more than `change_percent` % of the pixels changed
    brightness by more than `pixel_change`. Video compression makes every
    pixel wobble a little each second (many pixels, small change), while a new
    digit flips its strokes between dark and light (few pixels, big change).
    An average over all pixels mixes the two up; this test keeps them apart.
    On the sample video, noise was about 0.1% and the smallest real digit
    change 4.6%.
    """

    def __init__(self, engine: OcrEngine, preprocess: Callable[[np.ndarray], np.ndarray],
                 change_percent: float = 1.0, pixel_change: int = 40,
                 refresh_seconds: float = 10.0) -> None:
        self._engine = engine
        self._preprocess = preprocess
        self._change_percent = change_percent
        self._pixel_change = pixel_change
        # Safety net: run OCR at least this often even if nothing seems to
        # change, so a change the test misses is caught before the next ball.
        self._refresh_seconds = refresh_seconds
        # The crop that produced the cached result. Comparing against it (and
        # not against the previous second's crop) means a slow fade still
        # triggers OCR once the total change is big enough.
        self._ref_gray: np.ndarray | None = None
        self._ocr_ts: float | None = None
        self._cached: tuple[str, float] = ("", 0.0)
        self.last_processed: np.ndarray | None = None  # for --debug images
        self.calls = 0
        self.hits = 0
        self.refreshes = 0   # OCR runs forced by the safety net

    def changed_percent(self, gray: np.ndarray) -> float:
        """Share (%) of pixels whose brightness moved by more than `pixel_change`."""
        diff = np.abs(gray.astype(np.int16) - self._ref_gray.astype(np.int16))
        return 100.0 * float((diff > self._pixel_change).mean())

    def read(self, crop: np.ndarray, ts: float) -> tuple[str, float, bool]:
        """Return (text, confidence, ran_ocr) for the crop seen at time `ts`."""
        self.calls += 1
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        if self._ref_gray is not None and gray.shape == self._ref_gray.shape:
            refresh_due = (self._refresh_seconds > 0
                           and ts - self._ocr_ts >= self._refresh_seconds)
            if self.changed_percent(gray) <= self._change_percent:
                if not refresh_due:
                    self.hits += 1
                    return self._cached[0], self._cached[1], False
                self.refreshes += 1

        self.last_processed = self._preprocess(crop)
        text, conf = self._engine.read(self.last_processed)
        self._ref_gray = gray
        self._ocr_ts = ts
        self._cached = (text, conf)
        return text, conf, True
