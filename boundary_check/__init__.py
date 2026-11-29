"""Boundary check: label each delivery in a match video as SIX, FOUR or NO BOUNDARY
by reading the scoreboard with OCR.

From Python:

    from boundary_check import detect_boundaries
    balls = detect_boundaries("match.mp4", first_innings=2)
"""

from .api import BoundaryCheckError, BoundaryCheckResult, detect_boundaries, run_boundary_check

__version__ = "0.2.0"
__all__ = ["detect_boundaries", "run_boundary_check", "BoundaryCheckError", "BoundaryCheckResult"]
