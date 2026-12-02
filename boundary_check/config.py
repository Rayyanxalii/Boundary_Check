"""Load and validate config/broadcasters.yaml into typed dataclasses.

Validation happens here, once, so the rest of the code can trust the values
instead of re-checking them.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

# (x, y, w, h) in pixels
Box = tuple[int, int, int, int]

# The project's own config file, found from this file's location so it works
# from any current directory.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "broadcasters.yaml"

OCR_ENGINES = ("easyocr", "tesseract")
THRESHOLD_MODES = ("otsu", "adaptive", "none")
SCORE_FORMATS = ("runs_first", "wickets_first")


class ConfigError(ValueError):
    """Raised when the YAML file is missing, malformed or has invalid values."""


@dataclass(frozen=True)
class Settings:
    """The `default:` block. Defaults match the spec, so the block may be partial."""

    sample_every_seconds: float = 1.0
    ocr_engine: str = "easyocr"
    ocr_min_confidence: float = 0.40
    upscale: int = 3
    # Speed options, OFF by default: on the sample video both made reading
    # much faster but much less accurate (see CODEBASE.md, "Speed experiments").
    # ocr_target_height: enlarge a crop only until its text is this many pixels
    # tall (never more than `upscale`); 0 = always enlarge by `upscale`.
    ocr_target_height: int = 0
    # ocr_skip_detection: skip EasyOCR's "where is the text?" step and read the
    # whole box as one line.
    ocr_skip_detection: bool = False
    threshold: str = "otsu"
    min_consistent_readings: int = 2
    max_run_jump: int = 7
    long_gap_seconds: float = 60
    # If one rejected value is read this long while the accepted value never
    # shows, the accepted value was a misread and is replaced (0 = never).
    correction_seconds: float = 10
    # OCR cache (replaces the spec's crop_change_threshold, a mean pixel
    # difference, which noisy video always exceeded): reuse the last text
    # unless more than crop_change_percent % of pixels changed by more than
    # crop_pixel_change, and re-run OCR at least every ocr_refresh_seconds.
    crop_change_percent: float = 1.0
    crop_pixel_change: int = 40
    ocr_refresh_seconds: float = 10
    ball_match_tolerance_seconds: float = 10
    # Automatic scoreboard finding (when no --broadcaster is given): how many
    # frames to sample, and which horizontal strips to search, in order, as
    # [top, bottom] fractions of the frame height. The scoreboards in this
    # project are always at the bottom, so only the bottom 30% is searched;
    # add e.g. [0.0, 0.3] to also try the top if nothing is found there.
    find_frames: int = 40
    # ...looked at in batches of this many, stopping as soon as the scoreboard is
    # found (each batch spread over the whole video). 0 = all find_frames at once.
    find_batch_frames: int = 10
    search_bands: tuple = ((0.7, 1.0),)
    # Match situation (start score/overs, target, total overs, innings): when the
    # find pass did not run (scoreboard reused or calibrated), this many extra
    # frames are OCR'd to read the chase graphic. 0 = do not read the situation.
    situation_frames: int = 8
    # Batter names: OCR one frame between every two balls to read who is batting
    # and who faced each ball (players.json). false = do not read names.
    read_player_names: bool = True


@dataclass(frozen=True)
class Broadcaster:
    """One entry under `broadcasters:`. Boxes may be None until calibrated."""

    name: str
    reference_resolution: tuple[int, int]
    score_box: Box | None
    overs_box: Box | None
    score_format: str = "runs_first"
    score_separators: str = "-/"


@dataclass(frozen=True)
class Config:
    settings: Settings
    broadcasters: dict[str, Broadcaster]

    def broadcaster(self, name: str) -> Broadcaster:
        if name not in self.broadcasters:
            known = ", ".join(sorted(self.broadcasters)) or "(none)"
            raise ConfigError(f"Unknown broadcaster '{name}'. Known broadcasters: {known}")
        return self.broadcasters[name]


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping with 'default' and 'broadcasters'")

    settings = _parse_settings(raw.get("default") or {})

    raw_broadcasters = raw.get("broadcasters") or {}
    if not isinstance(raw_broadcasters, dict):
        raise ConfigError("'broadcasters' must be a mapping of name -> settings")
    broadcasters = {
        name: _parse_broadcaster(str(name), entry) for name, entry in raw_broadcasters.items()
    }
    return Config(settings=settings, broadcasters=broadcasters)


def with_settings(config: Config, overrides: dict) -> Config:
    """A copy of `config` with some settings changed, checked like the config file.

    Used by callers of the Python API that need a different value for one run
    (the commentary prototype reads the scoreboard every 2 s instead of every 1 s).
    """
    raw = {**asdict(config.settings), **overrides}
    return Config(settings=_parse_settings(raw), broadcasters=config.broadcasters)


def save_broadcaster_boxes(path: str | Path, name: str, resolution: tuple[int, int],
                           score_box: Box, overs_box: Box | None) -> None:
    """Write calibrated boxes for one broadcaster into the YAML file.

    Rewriting the file with PyYAML would delete every comment, so this edits
    the text instead: it replaces that broadcaster's block (or adds a new one)
    and leaves everything else as it was. The result is written to a temporary
    file and reloaded first, and the real file is only replaced if the reload
    shows exactly the intended change.
    """
    path = Path(path)
    before = load_config(path)
    existing = before.broadcasters.get(name)
    score_format = existing.score_format if existing else "runs_first"
    separators = existing.score_separators if existing else "-/"

    block = [
        f"  {name}:",
        f"    reference_resolution: [{resolution[0]}, {resolution[1]}]",
        f"    score_box: {_box_text(score_box)}",
        f"    overs_box: {_box_text(overs_box)}",
        f"    score_format: {score_format}",
        f"    score_separators: {json.dumps(separators)}",
    ]
    lines = path.read_text(encoding="utf-8").splitlines()
    new_text = "\n".join(_replace_broadcaster_block(lines, name, block)) + "\n"

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    try:
        after = load_config(tmp)
        expected = Broadcaster(name, (int(resolution[0]), int(resolution[1])), tuple(score_box),
                               None if overs_box is None else tuple(overs_box),
                               score_format, separators)
        others_before = {k: v for k, v in before.broadcasters.items() if k != name}
        others_after = {k: v for k, v in after.broadcasters.items() if k != name}
        if (after.settings != before.settings or others_after != others_before
                or after.broadcasters.get(name) != expected):
            raise ConfigError("Could not update the config file safely. Add this block under "
                              "'broadcasters:' by hand:\n" + "\n".join(block))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _replace_broadcaster_block(lines: list[str], name: str, block: list[str]) -> list[str]:
    section = _find_line(lines, r"broadcasters:\s*(#.*)?", 0, len(lines))
    if section is None:
        return lines + ["", "broadcasters:"] + block

    # The section runs until the next top-level key (a line with no indent).
    section_end = len(lines)
    for i in range(section + 1, len(lines)):
        if lines[i].strip() and not lines[i][0].isspace() and not lines[i].startswith("#"):
            section_end = i
            break

    start = _find_line(lines, rf"  {re.escape(name)}:\s*(#.*)?", section + 1, section_end)
    if start is None:
        insert_at = _last_content_line(lines, section, section_end) + 1
        return lines[:insert_at] + block + lines[insert_at:]

    # The entry ends at the next line indented 2 spaces or less (the next broadcaster).
    end = section_end
    for i in range(start + 1, section_end):
        stripped = lines[i].strip()
        if stripped and len(lines[i]) - len(lines[i].lstrip()) <= 2:
            end = i
            break
    end = _last_content_line(lines, start, end) + 1  # keep blank lines between entries
    return lines[:start] + block + lines[end:]


def _find_line(lines: list[str], pattern: str, start: int, end: int) -> int | None:
    for i in range(start, end):
        if re.fullmatch(pattern, lines[i].rstrip()):
            return i
    return None


def _last_content_line(lines: list[str], start: int, end: int) -> int:
    last = start
    for i in range(start, end):
        if lines[i].strip():
            last = i
    return last


def _box_text(box: Box | None) -> str:
    return "null" if box is None else "[" + ", ".join(str(int(v)) for v in box) + "]"


def _parse_settings(raw: Any) -> Settings:
    if not isinstance(raw, dict):
        raise ConfigError("'default' must be a mapping")
    # Unknown keys are almost always typos; failing loudly beats silently using a default.
    _reject_unknown_keys(raw, {f.name for f in fields(Settings)}, "default")
    if "search_bands" in raw:
        raw = {**raw, "search_bands": _parse_bands(raw["search_bands"])}
    s = Settings(**raw)
    _require(_is_int(s.find_frames) and s.find_frames >= 5, "default.find_frames must be a whole number >= 5")
    _require(_is_int(s.find_batch_frames) and s.find_batch_frames >= 0,
             "default.find_batch_frames must be a whole number >= 0 (0 = all frames at once)")
    _require(_is_int(s.situation_frames) and s.situation_frames >= 0,
             "default.situation_frames must be a whole number >= 0 (0 = off)")
    _require(isinstance(s.read_player_names, bool), "default.read_player_names must be true or false")

    _require(s.ocr_engine in OCR_ENGINES, f"default.ocr_engine must be one of {OCR_ENGINES}")
    _require(s.threshold in THRESHOLD_MODES, f"default.threshold must be one of {THRESHOLD_MODES}")
    _require(_is_number(s.sample_every_seconds) and s.sample_every_seconds > 0,
             "default.sample_every_seconds must be > 0")
    _require(_is_number(s.ocr_min_confidence) and 0 <= s.ocr_min_confidence <= 1,
             "default.ocr_min_confidence must be between 0 and 1")
    _require(_is_int(s.upscale) and s.upscale >= 1, "default.upscale must be an integer >= 1")
    _require(_is_int(s.ocr_target_height) and s.ocr_target_height >= 0,
             "default.ocr_target_height must be a whole number >= 0 (0 = off)")
    _require(isinstance(s.ocr_skip_detection, bool), "default.ocr_skip_detection must be true or false")
    _require(_is_int(s.min_consistent_readings) and s.min_consistent_readings >= 1,
             "default.min_consistent_readings must be an integer >= 1")
    _require(_is_int(s.max_run_jump) and s.max_run_jump >= 1,
             "default.max_run_jump must be an integer >= 1")
    for key in ("long_gap_seconds", "correction_seconds", "ocr_refresh_seconds",
                "ball_match_tolerance_seconds"):
        value = getattr(s, key)
        _require(_is_number(value) and value >= 0, f"default.{key} must be a number >= 0")
    _require(_is_number(s.crop_change_percent) and 0 <= s.crop_change_percent <= 100,
             "default.crop_change_percent must be between 0 and 100")
    _require(_is_int(s.crop_pixel_change) and 0 <= s.crop_pixel_change <= 255,
             "default.crop_pixel_change must be a whole number from 0 to 255")
    return s


def _parse_bands(raw: Any) -> tuple:
    message = ("default.search_bands must be a list of [top, bottom] pairs between 0 and 1, "
               "e.g. [[0.7, 1.0], [0.0, 0.3]]")
    _require(isinstance(raw, (list, tuple)) and len(raw) > 0, message)
    bands = []
    for band in raw:
        ok = (isinstance(band, (list, tuple)) and len(band) == 2 and all(_is_number(v) for v in band)
              and 0 <= band[0] < band[1] <= 1)
        _require(ok, message)
        bands.append((float(band[0]), float(band[1])))
    return tuple(bands)


def _parse_broadcaster(name: str, raw: Any) -> Broadcaster:
    where = f"broadcasters.{name}"
    if not isinstance(raw, dict):
        raise ConfigError(f"'{where}' must be a mapping")
    allowed = {f.name for f in fields(Broadcaster)} - {"name"}
    _reject_unknown_keys(raw, allowed, where)
    _require("reference_resolution" in raw, f"{where}.reference_resolution is required")

    res = raw["reference_resolution"]
    _require(isinstance(res, (list, tuple)) and len(res) == 2 and all(_is_int(v) and v > 0 for v in res),
             f"{where}.reference_resolution must be [width, height] with positive integers")

    score_format = raw.get("score_format", "runs_first")
    _require(score_format in SCORE_FORMATS, f"{where}.score_format must be one of {SCORE_FORMATS}")

    separators = raw.get("score_separators", "-/")
    _require(isinstance(separators, str) and len(separators) > 0,
             f"{where}.score_separators must be a non-empty string such as \"-/\"")

    return Broadcaster(
        name=name,
        reference_resolution=(int(res[0]), int(res[1])),
        score_box=_parse_box(raw.get("score_box"), f"{where}.score_box"),
        overs_box=_parse_box(raw.get("overs_box"), f"{where}.overs_box"),
        score_format=score_format,
        score_separators=separators,
    )


def _parse_box(raw: Any, where: str) -> Box | None:
    if raw is None:
        return None
    ok = (
        isinstance(raw, (list, tuple))
        and len(raw) == 4
        and all(_is_int(v) for v in raw)
        and raw[0] >= 0 and raw[1] >= 0 and raw[2] > 0 and raw[3] > 0
    )
    _require(ok, f"{where} must be null or [x, y, w, h] with integers (w and h > 0), got {raw!r}")
    return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))


def _reject_unknown_keys(raw: dict, allowed: set[str], where: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{where}': {', '.join(sorted(unknown))}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _is_int(value: Any) -> bool:
    # bool is a subclass of int in Python; `true` in YAML must not count as 1.
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float))) and not isinstance(value, bool)
