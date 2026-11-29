"""Convert between 'HH:MM:SS' text and seconds. Shared by the CLI and the tools."""

from __future__ import annotations


def parse_timestamp(text: str) -> float:
    """Turn 'HH:MM:SS', 'MM:SS' or plain seconds into seconds.

    Raises ValueError on bad input, so it can be used directly as an argparse `type`.
    """
    parts = str(text).strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(text)
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise ValueError(text) from None
    if any(n < 0 for n in numbers) or any(n >= 60 for n in numbers[1:]):
        raise ValueError(text)
    seconds = 0.0
    for n in numbers:
        seconds = seconds * 60 + n
    return seconds


parse_timestamp.__name__ = "timestamp"  # argparse shows this name in its error message


def format_timestamp(seconds: float) -> str:
    """Turn seconds into 'HH:MM:SS' (rounded down to the whole second)."""
    total = int(seconds)
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"
