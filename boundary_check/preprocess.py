"""Prepare a scoreboard crop for OCR (spec section 6.3).

Small text is the main reason OCR fails on scoreboards (Guntuboina et al.
§4.3, §6), so the crop is enlarged and turned into clean black-on-white text.
"""

from __future__ import annotations

import cv2
import numpy as np

PAD_PX = 10
# For adaptive thresholding: the neighbourhood (in pixels, after upscaling)
# each pixel is compared with. It should be bigger than a digit's stroke width.
ADAPTIVE_BLOCK = 31
ADAPTIVE_C = 10


def enlarge_factor(crop_height: int, upscale: float, target_height: int) -> float:
    """How much to enlarge a crop before OCR.

    With a target height, a crop is enlarged only until it is `target_height`
    pixels tall, and never more than `upscale` times. A small box (25 px)
    still gets the full x3, but a bigger box (e.g. 35 px, found automatically)
    only about x2: enlarging past what OCR needs just costs time, because OCR
    time grows with the number of pixels. target_height=0 always uses `upscale`.
    """
    if target_height > 0:
        return max(1.0, min(float(upscale), target_height / crop_height))
    return float(upscale)


def preprocess(crop: np.ndarray, upscale: float = 3, threshold: str = "otsu",
               target_height: int = 0) -> np.ndarray:
    """Return a grayscale image with dark text on a white background."""
    if crop.size == 0:
        raise ValueError("Empty crop: check the box sizes in the config")

    img = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop.copy()

    factor = enlarge_factor(img.shape[0], upscale, target_height)
    if factor > 1:
        img = cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)

    # A light blur smooths compression noise so the threshold gives clean edges.
    img = cv2.GaussianBlur(img, (3, 3), 0)

    if threshold == "otsu":
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif threshold == "adaptive":
        img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, ADAPTIVE_BLOCK, ADAPTIVE_C)
    elif threshold != "none":
        raise ValueError(f"Unknown threshold mode: {threshold!r}")

    # Light text on a dark bar (e.g. white overs on blue) comes out mostly
    # black. Tesseract needs dark text on white, so flip it. The text covers
    # less area than the background, so the mean tells which way round it is.
    if img.mean() < 127:
        img = 255 - img

    # Tesseract reads text that touches the image edge badly.
    return cv2.copyMakeBorder(img, PAD_PX, PAD_PX, PAD_PX, PAD_PX,
                              cv2.BORDER_CONSTANT, value=255)
